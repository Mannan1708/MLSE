import os
import time
from typing import Optional, Dict
import requests
from .base import BaseModel, ModelResponse
from ..dataset.mmlu_loader import MMLUQuestion
from ..parsing.answer_parser import AnswerParser


class GenericAPIModel(BaseModel):
    """
    Client for OpenAI-compatible LLM endpoints (e.g. vLLM, Ollama, OpenAI, Sheshnag API gateway).
    """

    def __init__(
        self,
        model_id: str,
        model_name: str,
        family: str,
        api_base: str = "http://localhost:8000/v1",
        api_key: Optional[str] = None
    ):
        super().__init__(model_id, model_name, family)
        self.api_base = api_base
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "EMPTY")

    def generate(
        self,
        question: MMLUQuestion,
        temperature: float = 0.7,
        run_id: int = 1,
        seed: Optional[int] = None
    ) -> ModelResponse:
        prompt = question.format_prompt()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": 128,
            "seed": seed
        }

        start_t = time.time()
        try:
            resp = requests.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["choices"][0]["message"]["content"]
            tokens_used = data.get("usage", {}).get("total_tokens", 50)
        except Exception as e:
            raw_text = f"API Error: {str(e)}"
            tokens_used = 0

        latency_ms = round((time.time() - start_t) * 1000, 2)
        parsed = AnswerParser.parse(raw_text)

        return ModelResponse(
            question_id=question.id,
            subject=question.subject,
            category=question.category,
            model_id=self.model_id,
            model_name=self.model_name,
            family=self.family,
            run_id=run_id,
            temperature=temperature,
            raw_output=raw_text,
            extracted_choice=parsed.choice,
            ground_truth=question.correct_choice,
            is_correct=(parsed.choice == question.correct_choice),
            latency_ms=latency_ms,
            token_count=tokens_used,
            parsing_confidence=parsed.confidence
        )

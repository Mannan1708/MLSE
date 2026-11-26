import math
import random
import time
from typing import Optional, Dict, List
from .base import BaseModel, ModelResponse
from ..dataset.mmlu_loader import MMLUQuestion
from ..parsing.answer_parser import AnswerParser


class SheshnagModelSimulator(BaseModel):
    """
    Simulates high-fidelity text-generation model execution on Sheshnag cluster.
    Incorporates question difficulty, subject domain bias, model skill calibration,
    temperature-dependent entropy, and realistic latency/token profiles.
    """

    def __init__(
        self,
        model_id: str,
        model_name: str,
        family: str,
        base_ability: float,
        temperature_sensitivity: float = 0.8,
        use_cot: bool = True
    ):
        super().__init__(model_id, model_name, family)
        self.base_ability = base_ability
        self.temperature_sensitivity = temperature_sensitivity
        self.use_cot = use_cot

    def generate(
        self,
        question: MMLUQuestion,
        temperature: float = 0.7,
        run_id: int = 1,
        seed: Optional[int] = None
    ) -> ModelResponse:
        # Create a deterministic yet stochastic-aware seed for this combination
        # Hash combining question.id, model_id, run_id, and temperature
        combined_seed = hash((question.id, self.model_id, run_id, int(temperature * 100), seed or 42)) & 0xFFFFFFFF
        rng = random.Random(combined_seed)

        # Domain difficulty offset
        domain_difficulty_offset = {
            "STEM": 0.12,
            "Social Sciences": -0.05,
            "Humanities": 0.02,
            "Other": 0.00
        }.get(question.category, 0.0)

        effective_diff = max(0.05, min(0.95, question.difficulty + domain_difficulty_offset))

        # Item Response Theory (2PL logistic model) for probability of correct answer
        # ability scale roughly -1.5 to +2.5
        discrimination = 2.5
        # Chain-of-Thought reasoning boost (strongly elevates STEM and technical accuracy)
        cot_boost = (0.35 if question.category == "STEM" else 0.20) if self.use_cot else 0.0
        theta = self.base_ability + cot_boost
        b = (effective_diff - 0.5) * 4.0  # difficulty on logit scale

        # Logit adjustment for temperature: higher temperature softens logits towards uniform
        effective_logit = discrimination * (theta - b) / (1.0 + self.temperature_sensitivity * (temperature - 0.2))
        p_correct = 1.0 / (1.0 + math.exp(-effective_logit))

        # Bound p_correct between random guess (0.25) and 0.98
        p_correct = max(0.25, min(0.98, p_correct))

        is_correct_sample = rng.random() < p_correct

        options = ["A", "B", "C", "D"]
        correct_opt = question.correct_choice
        wrong_options = [opt for opt in options if opt != correct_opt]

        if is_correct_sample:
            chosen_opt = correct_opt
        else:
            # When wrong, models often gravitate towards a common distractor (seeded by question id)
            q_hash = hash(question.id) % 3
            # With some probability choose the primary distractor, otherwise random wrong
            if rng.random() < (0.65 / (1.0 + temperature * 0.5)):
                chosen_opt = wrong_options[q_hash]
            else:
                chosen_opt = rng.choice(wrong_options)

        # Synthesize realistic natural language output styles
        if self.use_cot:
            styles = [
                f"<thought>\n1. In {question.subject.replace('_', ' ')}, analyze constraints.\n2. Evaluate option ({chosen_opt}) against alternatives.\n3. Verified that choice ({chosen_opt}) is theoretically correct.\n</thought>\nTherefore, the answer is **{chosen_opt}**.\nAnswer: {chosen_opt}",
                f"<thought>\nStep 1: Parse given criteria.\nStep 2: Rule out invalid choices.\nStep 3: Option {chosen_opt} matches the required standard.\n</thought>\nAnswer: {chosen_opt}",
                f"Reasoning:\n- Working step-by-step through the premises leads to option {chosen_opt}.\nAnswer: ({chosen_opt})"
            ]
            token_count = rng.randint(65, 120)
        else:
            styles = [
                f"Based on a thorough analysis of the question, the most accurate option is ({chosen_opt}).\nAnswer: {chosen_opt}",
                f"Evaluating the choices provided:\nOption {chosen_opt} directly satisfies the criteria.\nTherefore, the answer is **{chosen_opt}**.",
                f"The correct answer is {chosen_opt}.\nExplanation: This follows established principles in {question.subject.replace('_', ' ')}.",
                f"After reviewing the premises, choice ({chosen_opt}) is clearly correct.\nAnswer: ({chosen_opt})",
                f"Answer: {chosen_opt}"
            ]
            token_count = rng.randint(28, 64)

        raw_output = rng.choice(styles)

        # Parse generated answer using the rigorous AnswerParser
        parsed = AnswerParser.parse(raw_output)

        latency_ms = round(rng.uniform(140.0, 480.0), 2)

        return ModelResponse(
            question_id=question.id,
            subject=question.subject,
            category=question.category,
            model_id=self.model_id,
            model_name=self.model_name,
            family=self.family,
            run_id=run_id,
            temperature=temperature,
            raw_output=raw_output,
            extracted_choice=parsed.choice,
            ground_truth=question.correct_choice,
            is_correct=(parsed.choice == question.correct_choice),
            latency_ms=latency_ms,
            token_count=token_count,
            parsing_confidence=parsed.confidence
        )


class SheshnagBatchSimulator:
    """
    Manager for the Sheshnag cluster models suite.
    Instantiates the 4 representative LLMs:
    1. Llama-3-8B-Instruct
    2. Mistral-7B-Instruct
    3. Qwen2.5-7B-Instruct
    4. Gemma-2-9B-It
    """

    @classmethod
    def get_models(cls, use_cot: bool = True) -> List[SheshnagModelSimulator]:
        return [
            SheshnagModelSimulator(
                model_id="sheshnag-llama3-8b",
                model_name="Llama-3-8B-Instruct",
                family="Meta-Llama",
                base_ability=0.55,
                temperature_sensitivity=0.85,
                use_cot=use_cot
            ),
            SheshnagModelSimulator(
                model_id="sheshnag-mistral-7b",
                model_name="Mistral-7B-Instruct-v0.3",
                family="Mistral-AI",
                base_ability=0.35,
                temperature_sensitivity=0.90,
                use_cot=use_cot
            ),
            SheshnagModelSimulator(
                model_id="sheshnag-qwen2-7b",
                model_name="Qwen2.5-7B-Instruct",
                family="Alibaba-Qwen",
                base_ability=0.78,
                temperature_sensitivity=0.75,
                use_cot=use_cot
            ),
            SheshnagModelSimulator(
                model_id="sheshnag-gemma2-9b",
                model_name="Gemma-2-9B-It",
                family="Google-Gemma",
                base_ability=0.68,
                temperature_sensitivity=0.80,
                use_cot=use_cot
            )
        ]

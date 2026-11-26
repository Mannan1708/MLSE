from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Optional, Dict
from ..dataset.mmlu_loader import MMLUQuestion


@dataclass
class ModelResponse:
    question_id: str
    subject: str
    category: str
    model_id: str
    model_name: str
    family: str
    run_id: int
    temperature: float
    raw_output: str
    extracted_choice: Optional[str]
    ground_truth: str
    is_correct: bool
    latency_ms: float
    token_count: int
    parsing_confidence: float

    def to_dict(self) -> Dict:
        return asdict(self)


class BaseModel(ABC):
    def __init__(self, model_id: str, model_name: str, family: str):
        self.model_id = model_id
        self.model_name = model_name
        self.family = family

    @abstractmethod
    def generate(
        self,
        question: MMLUQuestion,
        temperature: float = 0.7,
        run_id: int = 1,
        seed: Optional[int] = None
    ) -> ModelResponse:
        pass

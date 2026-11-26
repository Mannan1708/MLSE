import json
import os
import random
from typing import List, Dict
from .mmlu_loader import MMLUQuestion, MMLULoader


class StratifiedSampler:
    """
    Performs balanced stratified sampling across MMLU subject categories
    (STEM, Humanities, Social Sciences, Other) and individual subjects.
    """

    def __init__(self, loader: MMLULoader):
        self.loader = loader

    def sample(self, total_questions: int = 2500, seed: int = 42, output_dir: str = "data/sampled") -> List[MMLUQuestion]:
        os.makedirs(output_dir, exist_ok=True)
        out_file = os.path.join(output_dir, f"stratified_{total_questions}_questions.json")

        if os.path.exists(out_file):
            with open(out_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if len(data) == total_questions:
                    return [MMLUQuestion.from_dict(d) for d in data]

        all_questions = self.loader.load_dataset(target_count=max(total_questions, 2500))

        # Group by subject
        by_subject: Dict[str, List[MMLUQuestion]] = {}
        for q in all_questions:
            by_subject.setdefault(q.subject, []).append(q)

        rng = random.Random(seed)
        sampled_questions: List[MMLUQuestion] = []

        subjects = sorted(list(by_subject.keys()))
        per_subject = total_questions // len(subjects)
        remainder = total_questions % len(subjects)

        for i, subj in enumerate(subjects):
            count = per_subject + (1 if i < remainder else 0)
            available = by_subject[subj]
            if len(available) >= count:
                sampled = rng.sample(available, count)
            else:
                sampled = list(available)
            sampled_questions.extend(sampled)

        # Shuffle sampled questions to prevent sequential subject ordering
        rng.shuffle(sampled_questions)

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump([q.to_dict() for q in sampled_questions], f, indent=2)

        return sampled_questions

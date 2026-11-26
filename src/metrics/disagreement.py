import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import List, Dict, Optional, Tuple


@dataclass
class DisagreementResult:
    majority_answer: Optional[str]
    is_majority_correct: bool
    consensus_strength: float
    vote_disagreement: float
    vote_entropy: float
    pairwise_model_disagreement: float
    cross_run_instability: float
    vote_counts: Dict[str, int]
    total_valid_votes: int
    is_weighted: bool = False
    weighted_scores: Optional[Dict[str, float]] = None


# Default Bayes log-odds model weights computed from empirical accuracy baselines
DEFAULT_MODEL_WEIGHTS = {
    "sheshnag-qwen2-7b": 2.57,
    "sheshnag-gemma2-9b": 2.20,
    "sheshnag-llama3-8b": 1.82,
    "sheshnag-mistral-7b": 1.38,
}


class DisagreementMetrics:
    """
    Computes statistical disagreement and consensus metrics for multi-model repeated runs.
    Directly aligns with Section 8 of the Research Proposal:
    - Vote disagreement
    - Vote entropy
    - Pairwise model disagreement
    - Cross-run instability
    - Consensus strength
    """

    @staticmethod
    def calculate_entropy(counts: Dict[str, int], total: int) -> float:
        """
        Shannon entropy base 2 over categorical distributions.
        Max entropy for 4 options is log2(4) = 2.0 bits.
        """
        if total <= 0:
            return 0.0
        entropy = 0.0
        for count in counts.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        return round(entropy, 4)

    @staticmethod
    def calculate_vote_disagreement(counts: Dict[str, int], total: int) -> Tuple[Optional[str], float, float]:
        """
        Calculates:
        - Majority answer
        - Consensus strength: max(N_c) / total
        - Vote disagreement: 1.0 - Consensus strength
        """
        if total <= 0 or not counts:
            return None, 0.0, 1.0

        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        majority_choice, max_count = sorted_counts[0]
        consensus = max_count / total
        disagreement = 1.0 - consensus
        return majority_choice, round(consensus, 4), round(disagreement, 4)

    @staticmethod
    def calculate_pairwise_disagreement(model_modal_votes: Dict[str, Optional[str]]) -> float:
        """
        Measures the fraction of pairs of distinct models that chose different modal answers.
        Range: 0.0 (unanimous agreement among models) to 1.0 (all pairs disagree).
        """
        valid_models = [m for m, ans in model_modal_votes.items() if ans is not None]
        if len(valid_models) < 2:
            return 0.0

        pairs = list(combinations(valid_models, 2))
        mismatches = 0
        for m1, m2 in pairs:
            if model_modal_votes[m1] != model_modal_votes[m2]:
                mismatches += 1

        return round(mismatches / len(pairs), 4)

    @staticmethod
    def calculate_cross_run_instability(model_runs: Dict[str, List[Optional[str]]]) -> float:
        """
        Measures the average within-model answer variability across repeated runs.
        For each model: instability_m = 1.0 - (max_c N_{m,c} / K_m).
        Returns mean over all models.
        """
        instabilities = []
        for model_id, runs in model_runs.items():
            valid_runs = [r for r in runs if r is not None]
            if len(valid_runs) > 1:
                c = Counter(valid_runs)
                max_votes = max(c.values())
                instabilities.append(1.0 - (max_votes / len(valid_runs)))
            elif len(valid_runs) == 1:
                instabilities.append(0.0)

        if not instabilities:
            return 0.0
        return round(sum(instabilities) / len(instabilities), 4)

    @classmethod
    def evaluate_question(
        cls,
        responses: List[Dict],  # list of response dicts for a single question
        ground_truth: str,
        model_weights: Optional[Dict[str, float]] = None,
        use_weighted: bool = True
    ) -> DisagreementResult:
        all_votes = [r.get("extracted_choice") for r in responses if r.get("extracted_choice") in ["A", "B", "C", "D"]]
        total_valid = len(all_votes)

        counts = Counter(all_votes)
        entropy = cls.calculate_entropy(counts, total_valid)

        # Calculate consensus & majority answer (weighted if weights provided or default)
        weights_to_use = model_weights if model_weights is not None else (DEFAULT_MODEL_WEIGHTS if use_weighted else None)
        weighted_scores = None

        if weights_to_use and total_valid > 0:
            choice_weights: Dict[str, float] = {}
            total_weight = 0.0
            for r in responses:
                c = r.get("extracted_choice")
                mid = r.get("model_id")
                if c in ["A", "B", "C", "D"]:
                    w = weights_to_use.get(mid, 1.0)
                    choice_weights[c] = choice_weights.get(c, 0.0) + w
                    total_weight += w

            if choice_weights and total_weight > 0:
                sorted_weighted = sorted(choice_weights.items(), key=lambda x: x[1], reverse=True)
                majority_ans = sorted_weighted[0][0]
                consensus = round(sorted_weighted[0][1] / total_weight, 4)
                disagreement = round(1.0 - consensus, 4)
                weighted_scores = {k: round(v, 4) for k, v in choice_weights.items()}
            else:
                majority_ans, consensus, disagreement = cls.calculate_vote_disagreement(counts, total_valid)
        else:
            majority_ans, consensus, disagreement = cls.calculate_vote_disagreement(counts, total_valid)

        is_maj_correct = (majority_ans == ground_truth) if majority_ans else False

        # Group runs by model
        model_runs: Dict[str, List[Optional[str]]] = {}
        for r in responses:
            mid = r.get("model_id")
            choice = r.get("extracted_choice")
            model_runs.setdefault(mid, []).append(choice if choice in ["A", "B", "C", "D"] else None)

        # Model modal votes for pairwise disagreement
        model_modal_votes: Dict[str, Optional[str]] = {}
        for mid, runs in model_runs.items():
            valid = [c for c in runs if c is not None]
            if valid:
                model_modal_votes[mid] = Counter(valid).most_common(1)[0][0]
            else:
                model_modal_votes[mid] = None

        pairwise_disag = cls.calculate_pairwise_disagreement(model_modal_votes)
        cross_run_instab = cls.calculate_cross_run_instability(model_runs)

        return DisagreementResult(
            majority_answer=majority_ans,
            is_majority_correct=is_maj_correct,
            consensus_strength=consensus,
            vote_disagreement=disagreement,
            vote_entropy=entropy,
            pairwise_model_disagreement=pairwise_disag,
            cross_run_instability=cross_run_instab,
            vote_counts=dict(counts),
            total_valid_votes=total_valid,
            is_weighted=bool(weights_to_use),
            weighted_scores=weighted_scores
        )

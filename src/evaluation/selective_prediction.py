import numpy as np
from typing import List, Dict, Any


class SelectivePredictor:
    """
    Simulates selective classification by rejecting or escalating responses
    with high disagreement scores, generating risk-coverage trade-off curves.
    """

    @staticmethod
    def compute_risk_coverage_curve(
        disagreement_scores: List[float],
        is_correct_list: List[bool],
        num_thresholds: int = 40
    ) -> Dict[str, Any]:
        """
        Sorts instances by disagreement score. Rejection policy accepts only questions
        with disagreement <= threshold tau.
        Returns coverage, selective accuracy, selective risk (1 - selective accuracy).
        """
        scores = np.array(disagreement_scores, dtype=float)
        corrects = np.array(is_correct_list, dtype=bool)
        n = len(scores)

        if n == 0:
            return {"coverages": [], "selective_accuracies": [], "selective_risks": [], "aurc": 0.0}

        # Thresholds spanning the score distribution
        thresholds = np.linspace(scores.min(), scores.max() + 1e-5, num_thresholds)
        coverages = []
        accuracies = []
        risks = []

        for tau in thresholds:
            accepted_mask = scores <= tau
            accepted_count = int(np.sum(accepted_mask))
            coverage = accepted_count / n

            if accepted_count > 0:
                acc = float(np.mean(corrects[accepted_mask]))
                risk = 1.0 - acc
            else:
                acc = 1.0
                risk = 0.0

            coverages.append(round(float(coverage), 4))
            accuracies.append(round(float(acc), 4))
            risks.append(round(float(risk), 4))

        # Sort by coverage ascending for proper curve integration
        order = np.argsort(coverages)
        cov_sorted = np.array(coverages)[order]
        risk_sorted = np.array(risks)[order]

        # Area under Risk-Coverage Curve (AURC)
        if hasattr(np, "trapezoid"):
            aurc = float(np.trapezoid(risk_sorted, cov_sorted))
        elif hasattr(np, "trapz"):
            aurc = float(np.trapz(risk_sorted, cov_sorted))
        else:
            from scipy.integrate import trapezoid
            aurc = float(trapezoid(risk_sorted, cov_sorted))

        return {
            "coverages": coverages,
            "selective_accuracies": accuracies,
            "selective_risks": risks,
            "thresholds": [round(float(t), 4) for t in thresholds],
            "aurc": round(aurc, 4),
            "full_coverage_accuracy": accuracies[-1] if accuracies else 0.0,
            "best_selective_accuracy": max(accuracies) if accuracies else 0.0
        }

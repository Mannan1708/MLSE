import numpy as np
from typing import List, Dict, Tuple


class CalibrationMetrics:
    """
    Computes calibration metrics (ECE, MCE, Brier score) and reliability diagrams
    treating consensus strength as confidence, and disagreement as uncertainty.
    """

    @staticmethod
    def calculate_brier_score(confidences: List[float], correct_flags: List[bool]) -> float:
        confs = np.array(confidences, dtype=float)
        targets = np.array(correct_flags, dtype=float)
        if len(confs) == 0:
            return 0.0
        return float(np.mean((confs - targets) ** 2))

    @staticmethod
    def calculate_ece_and_bins(
        confidences: List[float],
        correct_flags: List[bool],
        n_bins: int = 10
    ) -> Dict:
        """
        Expected Calibration Error: ECE = sum_{b} (|B_b| / N) * |acc(B_b) - conf(B_b)|.
        """
        confs = np.array(confidences, dtype=float)
        targets = np.array(correct_flags, dtype=float)
        n = len(confs)
        if n == 0:
            return {"ece": 0.0, "mce": 0.0, "bins": []}

        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        mce = 0.0
        bins_data = []

        for i in range(n_bins):
            low, high = bin_boundaries[i], bin_boundaries[i + 1]
            if i == n_bins - 1:
                mask = (confs >= low) & (confs <= high)
            else:
                mask = (confs >= low) & (confs < high)

            bin_count = int(np.sum(mask))
            if bin_count > 0:
                bin_acc = float(np.mean(targets[mask]))
                bin_conf = float(np.mean(confs[mask]))
                diff = abs(bin_acc - bin_conf)
                ece += (bin_count / n) * diff
                mce = max(mce, diff)
                bins_data.append({
                    "bin_index": i,
                    "range": [round(float(low), 2), round(float(high), 2)],
                    "count": bin_count,
                    "accuracy": round(bin_acc, 4),
                    "confidence": round(bin_conf, 4),
                    "calibration_gap": round(bin_acc - bin_conf, 4)
                })
            else:
                bins_data.append({
                    "bin_index": i,
                    "range": [round(float(low), 2), round(float(high), 2)],
                    "count": 0,
                    "accuracy": 0.0,
                    "confidence": round((low + high) / 2, 4),
                    "calibration_gap": 0.0
                })

        return {
            "ece": round(float(ece), 4),
            "mce": round(float(mce), 4),
            "bins": bins_data
        }

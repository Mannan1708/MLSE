import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from typing import Dict, List, Any


class AUROCEvaluator:
    """
    Evaluates discrimination power of disagreement signals (vote disagreement,
    entropy, pairwise disagreement) for predicting LLM answer errors.
    """

    @staticmethod
    def evaluate(
        scores: List[float],      # Disagreement scores (higher = more likely error)
        true_errors: List[int]    # 1 if answer was incorrect, 0 if correct
    ) -> Dict[str, Any]:
        y_true = np.array(true_errors, dtype=int)
        y_score = np.array(scores, dtype=float)

        # Edge cases: all correct or all wrong
        if len(np.unique(y_true)) < 2:
            return {
                "auroc": 0.5,
                "auprc": float(np.mean(y_true)),
                "roc_curve": {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]},
                "pr_curve": {"recall": [1.0, 0.0], "precision": [float(np.mean(y_true)), float(np.mean(y_true))]}
            }

        auroc = float(roc_auc_score(y_true, y_score))
        auprc = float(average_precision_score(y_true, y_score))

        fpr, tpr, roc_thresh = roc_curve(y_true, y_score)
        precision, recall, pr_thresh = precision_recall_curve(y_true, y_score)

        # Downsample curves to 50 evenly spaced points for fast JSON/dashboard serialization
        def sample_curve(x_arr, y_arr, num_pts=50):
            if len(x_arr) <= num_pts:
                return [round(float(v), 4) for v in x_arr], [round(float(v), 4) for v in y_arr]
            indices = np.linspace(0, len(x_arr) - 1, num_pts, dtype=int)
            return [round(float(x_arr[i]), 4) for i in indices], [round(float(y_arr[i]), 4) for i in indices]

        fpr_pts, tpr_pts = sample_curve(fpr, tpr)
        rec_pts, prec_pts = sample_curve(recall, precision)

        return {
            "auroc": round(auroc, 4),
            "auprc": round(auprc, 4),
            "roc_curve": {
                "fpr": fpr_pts,
                "tpr": tpr_pts
            },
            "pr_curve": {
                "recall": rec_pts,
                "precision": prec_pts
            }
        }

from enum import Enum
from typing import List, Dict, Any
import numpy as np


class DecisionAction(str, Enum):
    ACCEPT = "ACCEPT"
    RETRY = "RETRY"
    ESCALATE = "ESCALATE"


class DecisionPolicyEngine:
    """
    Implements the practical 3-Tier operational policy from Section 11 of the proposal:
    1. Low disagreement (<= tau_low): ACCEPT immediately (low cost, high confidence)
    2. Medium disagreement (tau_low < d <= tau_high): RETRY / DOUBLE-CHECK (moderate cost)
    3. High disagreement (> tau_high): ESCALATE to human / expensive verifier (high cost)
    """

    def __init__(
        self,
        tau_low: float = 0.20,
        tau_high: float = 0.50,
        verifier_accuracy: float = 0.98,
        retry_success_rate: float = 0.85,
        base_cost_per_query: float = 1.0,
        retry_cost_multiplier: float = 2.0,
        escalation_cost_multiplier: float = 8.0
    ):
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.verifier_accuracy = verifier_accuracy
        self.retry_success_rate = retry_success_rate
        self.base_cost_per_query = base_cost_per_query
        self.retry_cost_multiplier = retry_cost_multiplier
        self.escalation_cost_multiplier = escalation_cost_multiplier

    def classify_question(self, disagreement_score: float) -> DecisionAction:
        if disagreement_score <= self.tau_low:
            return DecisionAction.ACCEPT
        elif disagreement_score <= self.tau_high:
            return DecisionAction.RETRY
        else:
            return DecisionAction.ESCALATE

    def evaluate_policy(
        self,
        disagreement_scores: List[float],
        is_correct_list: List[bool]
    ) -> Dict[str, Any]:
        n = len(disagreement_scores)
        if n == 0:
            return {}

        accept_indices = []
        retry_indices = []
        escalate_indices = []

        for i, score in enumerate(disagreement_scores):
            action = self.classify_question(score)
            if action == DecisionAction.ACCEPT:
                accept_indices.append(i)
            elif action == DecisionAction.RETRY:
                retry_indices.append(i)
            else:
                escalate_indices.append(i)

        corrects = np.array(is_correct_list, dtype=bool)

        n_acc = len(accept_indices)
        n_ret = len(retry_indices)
        n_esc = len(escalate_indices)

        acc_rate_accept = float(np.mean(corrects[accept_indices])) if n_acc > 0 else 1.0
        acc_rate_retry = float(np.mean(corrects[retry_indices])) if n_ret > 0 else 0.0
        acc_rate_esc = float(np.mean(corrects[escalate_indices])) if n_esc > 0 else 0.0

        # Baseline accuracy (pure majority vote without escalation policy)
        baseline_acc = float(np.mean(corrects))

        # Effective system accuracy:
        # Accepted queries retain their raw accuracy.
        # Retried queries improve towards retry_success_rate.
        # Escalated queries resolve with verifier_accuracy.
        effective_correct = (
            (acc_rate_accept * n_acc) +
            (max(acc_rate_retry, self.retry_success_rate) * n_ret) +
            (self.verifier_accuracy * n_esc)
        )
        effective_system_accuracy = float(effective_correct / n)

        # Cost computations
        # Baseline cost (if all were simply accepted) = n * base_cost_per_query
        # 100% Full verification baseline cost = n * escalation_cost_multiplier
        # Policy cost = n_acc * 1.0 + n_ret * retry_mult + n_esc * esc_mult
        policy_total_cost = (
            (n_acc * self.base_cost_per_query) +
            (n_ret * self.base_cost_per_query * self.retry_cost_multiplier) +
            (n_esc * self.base_cost_per_query * self.escalation_cost_multiplier)
        )
        full_verification_cost = n * self.base_cost_per_query * self.escalation_cost_multiplier
        cost_savings_vs_full_verify = (full_verification_cost - policy_total_cost) / full_verification_cost

        return {
            "tau_low": self.tau_low,
            "tau_high": self.tau_high,
            "counts": {
                "accept": n_acc,
                "retry": n_ret,
                "escalate": n_esc,
                "total": n
            },
            "percentages": {
                "accept": round(n_acc / n * 100, 2),
                "retry": round(n_ret / n * 100, 2),
                "escalate": round(n_esc / n * 100, 2)
            },
            "raw_accuracies": {
                "accept": round(acc_rate_accept, 4),
                "retry": round(acc_rate_retry, 4),
                "escalate": round(acc_rate_esc, 4),
                "unassisted_baseline": round(baseline_acc, 4)
            },
            "post_policy_system_accuracy": round(effective_system_accuracy, 4),
            "relative_cost_index": round(policy_total_cost / (n * self.base_cost_per_query), 3),
            "cost_savings_vs_full_verification": round(cost_savings_vs_full_verify, 4),
            "error_interception_rate": round(
                (int(np.sum(~corrects[escalate_indices])) + int(np.sum(~corrects[retry_indices]))) / max(1, int(np.sum(~corrects))), 4
            )
        }

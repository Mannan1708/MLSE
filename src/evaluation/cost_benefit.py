from typing import List, Dict, Any
import numpy as np


class CostBenefitAnalyzer:
    """
    Analyzes the economic trade-off between inference compute cost,
    error reduction, and cost per correctly accepted answer.
    """

    @staticmethod
    def evaluate_cost_per_correct_answer(
        coverages: List[float],
        selective_accuracies: List[float],
        cost_per_query: float = 1.0,
        escalation_cost: float = 8.0
    ) -> List[Dict[str, Any]]:
        results = []
        for cov, acc in zip(coverages, selective_accuracies):
            # For accepted questions, cost is base cost
            # For rejected/escalated questions, cost is base + escalation cost
            total_effective_cost = (cov * cost_per_query) + ((1.0 - cov) * (cost_per_query + escalation_cost))
            
            # Correctly accepted answers = cov * acc
            effective_correct = max(1e-5, cov * acc)
            cost_per_correct = total_effective_cost / effective_correct

            results.append({
                "coverage": round(cov, 4),
                "accuracy": round(acc, 4),
                "error_rate": round(1.0 - acc, 4),
                "total_effective_cost": round(total_effective_cost, 4),
                "cost_per_correct_answer": round(cost_per_correct, 4)
            })
        return results

    @staticmethod
    def compute_pareto_frontier(
        sweep_data: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Extracts Pareto-optimal operating points minimizing error rate while minimizing cost.
        """
        sorted_points = sorted(sweep_data, key=lambda x: x["total_effective_cost"])
        pareto = []
        best_error = 1.0

        for pt in sorted_points:
            if pt["error_rate"] < best_error:
                pareto.append(pt)
                best_error = pt["error_rate"]

        return pareto

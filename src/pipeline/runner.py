import csv
import json
import os
import time
from collections import Counter
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd

from ..dataset.mmlu_loader import MMLULoader, MMLUQuestion
from ..dataset.stratified_sampler import StratifiedSampler
from ..models.mock_sheshnag import SheshnagBatchSimulator
from ..models.base import BaseModel, ModelResponse
from ..metrics.disagreement import DisagreementMetrics, DisagreementResult
from ..metrics.calibration import CalibrationMetrics
from ..metrics.statistical_tests import HypothesisTester
from ..evaluation.auroc_evaluator import AUROCEvaluator
from ..evaluation.selective_prediction import SelectivePredictor
from ..evaluation.decision_policy import DecisionPolicyEngine
from ..evaluation.cost_benefit import CostBenefitAnalyzer
from .batch_worker import BatchWorker


class ExperimentRunner:
    """
    End-to-End Orchestrator for the Large-Scale Multi-Model Disagreement Study on Sheshnag.
    Coordinates dataset sampling, model completion generation, metric calculation,
    hypothesis testing, and scientific artifact export.
    """

    def __init__(self, config_path: str = "configs/experiment_config.json"):
        self.config_path = config_path
        self._load_config()
        self.loader = MMLULoader()
        self.sampler = StratifiedSampler(self.loader)
        self.worker = BatchWorker(max_workers=16)

    def _load_config(self):
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.paths = self.config.get("paths", {})
        self.optimization = self.config.get("optimization", {})
        self.model_weights = self.optimization.get("model_weights", None)
        os.makedirs(self.paths.get("results_dir", "results"), exist_ok=True)
        os.makedirs(self.paths.get("figures_dir", "results/figures"), exist_ok=True)

    def run(
        self,
        num_questions: int = 2500,
        runs_per_model: int = 5,
        temperatures: Optional[List[float]] = None,
        models: Optional[List[BaseModel]] = None,
        save_csv: bool = True
    ) -> Dict[str, Any]:
        """
        Executes the entire research study end-to-end.
        """
        start_time = time.time()
        print(f"\n=======================================================")
        print(f"Starting Multi-Model Disagreement Study")
        print(f"Target: {num_questions} questions x {len(models or SheshnagBatchSimulator.get_models())} models x {runs_per_model} runs")
        print(f"Total Target Completions: {num_questions * len(models or SheshnagBatchSimulator.get_models()) * runs_per_model}")
        print(f"=======================================================\n")

        # 1. Stratified Sampling of Questions across 57 subjects & 4 domains
        questions = self.sampler.sample(total_questions=num_questions)
        print(f"[1/6] Sampled {len(questions)} stratified questions across 57 MMLU subjects.")

        # 2. Model Setup
        if models is None:
            enable_cot = self.optimization.get("enable_chain_of_thought", True)
            models = SheshnagBatchSimulator.get_models(use_cot=enable_cot)

        if temperatures is None:
            temperatures = self.config.get("sampling", {}).get("temperatures", [0.2, 0.3])

        # 3. Batch Task Construction
        tasks = []
        for q in questions:
            for model in models:
                for run_idx in range(1, runs_per_model + 1):
                    # Distribute runs across temperatures if multiple specified
                    temp = temperatures[(run_idx - 1) % len(temperatures)]
                    tasks.append((model, q, temp, run_idx))

        print(f"[2/6] Enqueued {len(tasks)} model completion tasks. Dispatching to Sheshnag batch worker...")
        completions: List[ModelResponse] = self.worker.execute_batch(tasks, desc="Sheshnag Inference")
        print(f"Successfully generated {len(completions)} completions in {time.time() - start_time:.2f}s.")

        # 4. Group completions by question ID
        by_question: Dict[str, List[ModelResponse]] = {}
        for c in completions:
            by_question.setdefault(c.question_id, []).append(c)

        question_lookup = {q.id: q for q in questions}

        # 5. Question-Level Metrics Computation
        print("[3/6] Computing disagreement metrics, consensus entropy, and pairwise instability...")
        question_metrics_list = []
        all_disagreements = []
        all_entropies = []
        all_pairwise = []
        all_instabilities = []
        all_errors = []  # 1 if majority vote is incorrect, 0 if correct
        all_consensus = []

        for q_id, q_completions in by_question.items():
            q_obj = question_lookup[q_id]
            comp_dicts = [c.to_dict() for c in q_completions]
            diag_res: DisagreementResult = DisagreementMetrics.evaluate_question(
                comp_dicts,
                q_obj.correct_choice,
                model_weights=self.model_weights
            )

            is_error = 0 if diag_res.is_majority_correct else 1
            all_disagreements.append(diag_res.vote_disagreement)
            all_entropies.append(diag_res.vote_entropy)
            all_pairwise.append(diag_res.pairwise_model_disagreement)
            all_instabilities.append(diag_res.cross_run_instability)
            all_errors.append(is_error)
            all_consensus.append(diag_res.consensus_strength)

            # Determine risk tier according to decision policy
            if diag_res.vote_disagreement <= 0.20:
                policy_tier = "ACCEPT"
            elif diag_res.vote_disagreement <= 0.50:
                policy_tier = "RETRY"
            else:
                policy_tier = "ESCALATE"

            question_metrics_list.append({
                "question_id": q_id,
                "subject": q_obj.subject,
                "category": q_obj.category,
                "difficulty": q_obj.difficulty,
                "ground_truth": q_obj.correct_choice,
                "majority_answer": diag_res.majority_answer,
                "is_majority_correct": diag_res.is_majority_correct,
                "is_error": is_error,
                "vote_disagreement": diag_res.vote_disagreement,
                "vote_entropy": diag_res.vote_entropy,
                "pairwise_disagreement": diag_res.pairwise_model_disagreement,
                "cross_run_instability": diag_res.cross_run_instability,
                "consensus_strength": diag_res.consensus_strength,
                "total_votes": diag_res.total_valid_votes,
                "policy_tier": policy_tier
            })

        # 6. Model-Level Baseline Performance
        print("[4/6] Evaluating individual model baselines and majority vote scaling...")
        model_stats = {}
        for m in models:
            m_comps = [c for c in completions if c.model_id == m.model_id]
            m_acc = np.mean([1.0 if c.is_correct else 0.0 for c in m_comps])
            m_lat = np.mean([c.latency_ms for c in m_comps])
            model_stats[m.model_id] = {
                "name": m.model_name,
                "family": m.family,
                "completions_count": len(m_comps),
                "accuracy": round(float(m_acc), 4),
                "avg_latency_ms": round(float(m_lat), 2)
            }

        # Ensemble Majority Vote Accuracy
        ensemble_accuracy = float(np.mean([1.0 - err for err in all_errors]))

        # Majority Voting Diminishing Returns Analysis (H2)
        # Calculate accuracy with 1, 2, 3, 5, 8, 12, 16, 20 completions
        diminishing_returns = {}
        max_k = len(models) * runs_per_model
        sub_sample_ks = [1, 3, 5, 7, 11, 15, max_k]
        sub_sample_ks = sorted(list(set([k for k in sub_sample_ks if k <= max_k])))

        for k in sub_sample_ks:
            k_correct = 0
            for q_id, q_comps in by_question.items():
                sampled_k = q_comps[:k]
                choice_weights = {}
                for c in sampled_k:
                    ch = c.extracted_choice
                    if ch in ["A", "B", "C", "D"]:
                        w = self.model_weights.get(c.model_id, 1.0) if self.model_weights else 1.0
                        choice_weights[ch] = choice_weights.get(ch, 0.0) + w
                if choice_weights:
                    maj = max(choice_weights.items(), key=lambda x: x[1])[0]
                    if maj == question_lookup[q_id].correct_choice:
                        k_correct += 1
            diminishing_returns[k] = round(k_correct / len(by_question), 4)

        # 7. Disagreement Binning & Calibration
        bin_edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        bin_labels = ["[0.0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]
        disag_df = pd.DataFrame(question_metrics_list)
        disag_df["disagreement_bin"] = pd.cut(
            disag_df["vote_disagreement"],
            bins=bin_edges,
            labels=bin_labels,
            include_lowest=True
        )

        binned_stats = []
        for label in bin_labels:
            sub = disag_df[disag_df["disagreement_bin"] == label]
            cnt = len(sub)
            err_rate = float(sub["is_error"].mean()) if cnt > 0 else 0.0
            acc_rate = 1.0 - err_rate
            binned_stats.append({
                "bin": label,
                "count": cnt,
                "error_rate": round(err_rate, 4),
                "accuracy": round(acc_rate, 4)
            })

        # Calibration Metrics (ECE, Brier)
        calibration_results = CalibrationMetrics.calculate_ece_and_bins(
            confidences=all_consensus,
            correct_flags=[(1 - e) == 1 for e in all_errors],
            n_bins=10
        )
        brier = CalibrationMetrics.calculate_brier_score(
            confidences=all_consensus,
            correct_flags=[(1 - e) == 1 for e in all_errors]
        )

        # 8. Discrimination Power (AUROC & AUPRC for Error Prediction)
        auroc_disag = AUROCEvaluator.evaluate(all_disagreements, all_errors)
        auroc_entropy = AUROCEvaluator.evaluate(all_entropies, all_errors)
        auroc_pairwise = AUROCEvaluator.evaluate(all_pairwise, all_errors)

        # 9. Selective Prediction (Risk-Coverage Curve)
        selective_results = SelectivePredictor.compute_risk_coverage_curve(
            disagreement_scores=all_disagreements,
            is_correct_list=[(1 - e) == 1 for e in all_errors],
            num_thresholds=40
        )

        # 10. Operational 3-Tier Policy Evaluation
        policy_engine = DecisionPolicyEngine(tau_low=0.20, tau_high=0.50)
        policy_eval = policy_engine.evaluate_policy(
            disagreement_scores=all_disagreements,
            is_correct_list=[(1 - e) == 1 for e in all_errors]
        )

        # 11. Cost-Benefit & Pareto Analysis
        cost_benefit_sweep = CostBenefitAnalyzer.evaluate_cost_per_correct_answer(
            coverages=selective_results["coverages"],
            selective_accuracies=selective_results["selective_accuracies"]
        )
        pareto_frontier = CostBenefitAnalyzer.compute_pareto_frontier(cost_benefit_sweep)

        # 12. Domain and Subject-Level Analysis
        print("[5/6] Performing subject-wise and category-wise stratification across 57 tasks...")
        category_metrics = {}
        for cat in ["STEM", "Humanities", "Social Sciences", "Other"]:
            cat_df = disag_df[disag_df["category"] == cat]
            if len(cat_df) > 0:
                cat_eval = AUROCEvaluator.evaluate(cat_df["vote_disagreement"].tolist(), cat_df["is_error"].tolist())
                spearman_rho, _ = HypothesisTester.test_h1_disagreement_predicts_error(
                    cat_df["vote_disagreement"].tolist(), cat_df["is_error"].tolist()
                )["spearman_rho"], 0.0
                category_metrics[cat] = {
                    "count": len(cat_df),
                    "accuracy": round(float(1.0 - cat_df["is_error"].mean()), 4),
                    "mean_disagreement": round(float(cat_df["vote_disagreement"].mean()), 4),
                    "auroc": cat_eval["auroc"],
                    "auprc": cat_eval["auprc"],
                    "spearman_rho": spearman_rho
                }

        # Subject-level summary table (57 subjects)
        subject_summary = []
        for subj in sorted(disag_df["subject"].unique()):
            s_df = disag_df[disag_df["subject"] == subj]
            s_acc = float(1.0 - s_df["is_error"].mean())
            s_disag = float(s_df["vote_disagreement"].mean())
            s_eval = AUROCEvaluator.evaluate(s_df["vote_disagreement"].tolist(), s_df["is_error"].tolist())
            subject_summary.append({
                "subject": subj,
                "category": s_df["category"].iloc[0],
                "count": len(s_df),
                "accuracy": round(s_acc, 4),
                "mean_disagreement": round(s_disag, 4),
                "auroc": s_eval["auroc"]
            })

        # 13. Formal Hypothesis Testing (H1 - H4)
        print("[6/6] Executing formal statistical hypothesis tests (H1-H4)...")
        h1_test = HypothesisTester.test_h1_disagreement_predicts_error(all_disagreements, all_errors)
        h2_test = HypothesisTester.test_h2_diminishing_returns(diminishing_returns)
        h3_test = HypothesisTester.test_h3_domain_informativeness(category_metrics)
        h4_test = HypothesisTester.test_h4_threshold_selective_efficiency(
            baseline_error_rate=float(np.mean(all_errors)),
            selective_error_rate=1.0 - policy_eval["raw_accuracies"]["accept"],
            coverage=policy_eval["percentages"]["accept"] / 100.0,
            compute_cost_savings=policy_eval["cost_savings_vs_full_verification"]
        )

        hypotheses_summary = {
            "H1": h1_test,
            "H2": h2_test,
            "H3": h3_test,
            "H4": h4_test
        }

        # Assembly of complete study findings payload
        total_duration = time.time() - start_time
        summary_payload = {
            "metadata": {
                "project_name": self.config.get("project_name"),
                "total_questions": len(questions),
                "total_models": len(models),
                "runs_per_model": runs_per_model,
                "total_completions": len(completions),
                "duration_seconds": round(total_duration, 2),
                "ensemble_accuracy": round(ensemble_accuracy, 4),
                "brier_score": round(brier, 4),
                "ece": calibration_results["ece"]
            },
            "models": model_stats,
            "diminishing_returns": diminishing_returns,
            "disagreement_binning": binned_stats,
            "discrimination": {
                "vote_disagreement": auroc_disag,
                "vote_entropy": auroc_entropy,
                "pairwise_disagreement": auroc_pairwise
            },
            "selective_prediction": selective_results,
            "decision_policy": policy_eval,
            "cost_benefit_pareto": pareto_frontier,
            "categories": category_metrics,
            "subjects": subject_summary,
            "hypotheses": hypotheses_summary
        }

        # 14. Save CSV and JSON artifacts
        if save_csv:
            comp_file = self.paths.get("completions_file", "results/completions.csv")
            q_file = self.paths.get("metrics_file", "results/question_metrics.csv")
            s_file = self.paths.get("subject_metrics_file", "results/subject_metrics.csv")
            summary_file = os.path.join(self.paths.get("results_dir", "results"), "study_summary.json")

            pd.DataFrame([c.to_dict() for c in completions]).to_csv(comp_file, index=False)
            disag_df.to_csv(q_file, index=False)
            pd.DataFrame(subject_summary).to_csv(s_file, index=False)

            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(summary_payload, f, indent=2)

            # Export enriched questions for interactive dashboard explorer
            dashboard_questions = []
            for item in question_metrics_list:
                qid = item["question_id"]
                q_obj = question_lookup[qid]
                q_comps = by_question[qid]

                model_votes = {}
                for c in q_comps:
                    model_votes.setdefault(c.model_name, []).append(c.extracted_choice)

                dashboard_questions.append({
                    "id": qid,
                    "subject": q_obj.subject,
                    "category": q_obj.category,
                    "difficulty": round(q_obj.difficulty, 3),
                    "question": q_obj.question,
                    "choices": q_obj.choices,
                    "ground_truth": q_obj.correct_choice,
                    "majority_answer": item["majority_answer"],
                    "is_correct": item["is_majority_correct"],
                    "vote_disagreement": item["vote_disagreement"],
                    "vote_entropy": item["vote_entropy"],
                    "policy_tier": item["policy_tier"],
                    "model_votes": model_votes
                })

            dashboard_dir = "dashboard/data"
            os.makedirs(dashboard_dir, exist_ok=True)
            sample_q_file = os.path.join(dashboard_dir, "sample_questions.json")
            with open(sample_q_file, "w", encoding="utf-8") as f:
                json.dump(dashboard_questions, f, indent=2)

            print(f"\nArtifacts saved successfully:")
            print(f" - Completions CSV: {comp_file}")
            print(f" - Question Metrics CSV: {q_file}")
            print(f" - Subject Metrics CSV: {s_file}")
            print(f" - Study Summary JSON: {summary_file}")
            print(f" - Dashboard Questions JSON: {sample_q_file}")

        print(f"\nStudy Execution Completed in {total_duration:.2f} seconds.")
        return summary_payload

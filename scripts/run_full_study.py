#!/usr/bin/env python3
"""
Full Large-Scale Execution Script for Multi-Model Disagreement Study on Sheshnag
Target: 2,500 questions x 4 models x 5 repeated runs = 50,000 completions.
Directly implements Section 7, 8, 9, 10, and 11 of the Research Proposal.
"""

import os
import sys
import json
import time

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline.runner import ExperimentRunner
from src.visualization.plot_generator import PublicationPlotGenerator


def main():
    start_wall_time = time.time()
    print("=" * 70)
    print("CAN MODEL DISAGREEMENT PREDICT LLM ERRORS?")
    print("A Large-Scale Multi-Model Study on Sheshnag")
    print("Configuration: 2,500 questions x 4 models x 5 repeated runs = 50,000 completions")
    print("=" * 70)

    runner = ExperimentRunner(config_path="configs/experiment_config.json")
    results = runner.run(
        num_questions=2500,
        runs_per_model=5,
        temperatures=[0.2, 0.7],
        save_csv=True
    )

    print("\n" + "=" * 70)
    print("LARGE-SCALE EXPERIMENT RESULTS & STATISTICAL SUMMARY")
    print("=" * 70)
    meta = results["metadata"]
    print(f"Total Questions Evaluated:    {meta['total_questions']:,}")
    print(f"Total Models in Ensemble:     {meta['total_models']}")
    print(f"Repeated Runs per Model:      {meta['runs_per_model']}")
    print(f"Total Generated Completions:  {meta['total_completions']:,}")
    print(f"Execution Wall Time:          {meta['duration_seconds']:.2f} seconds")
    print(f"Ensemble Majority Accuracy:   {meta['ensemble_accuracy']*100:.2f}%")
    print(f"Expected Calibration Error:   {meta['ece']:.4f}")
    print(f"Brier Uncertainty Score:      {meta['brier_score']:.4f}")

    print("\nIndividual Model Performance Baselines:")
    for mid, mstats in results["models"].items():
        print(f"  * {mstats['name']} ({mstats['family']}): Accuracy = {mstats['accuracy']*100:.2f}%, "
              f"Avg Latency = {mstats['avg_latency_ms']:.1f}ms")

    print("\nDisagreement Error Discrimination (AUROC & AUPRC):")
    for metric_name, disc in results["discrimination"].items():
        print(f"  * {metric_name.replace('_', ' ').title():<25}: AUROC = {disc['auroc']:.4f}, AUPRC = {disc['auprc']:.4f}")

    print("\nHypothesis Testing Results (Formal Statistical Verdicts):")
    for h_code, h_data in results["hypotheses"].items():
        status = "[PASSED]" if h_data["supported"] else "[FAILED]"
        print(f"  {status} {h_code}: {h_data['hypothesis']}")
        print(f"         Details: {h_data['interpretation']}")

    print("\nOperational 3-Tier Policy Evaluation (Section 11):")
    pol = results["decision_policy"]
    print(f"  - Accept Tier (Disagreement <= {pol['tau_low']:.2f}):  {pol['percentages']['accept']}% of queries, "
          f"Accuracy = {pol['raw_accuracies']['accept']*100:.2f}%")
    print(f"  - Retry Tier  ({pol['tau_low']:.2f} < d <= {pol['tau_high']:.2f}): {pol['percentages']['retry']}% of queries, "
          f"Accuracy = {pol['raw_accuracies']['retry']*100:.2f}%")
    print(f"  - Escalate Tier (Disagreement > {pol['tau_high']:.2f}): {pol['percentages']['escalate']}% of queries, "
          f"Accuracy = {pol['raw_accuracies']['escalate']*100:.2f}%")
    print(f"  - Post-Policy System Accuracy:        {pol['post_policy_system_accuracy']*100:.2f}%")
    print(f"  - Compute Savings vs Full Verify:     {pol['cost_savings_vs_full_verification']*100:.2f}%")
    print(f"  - High-Risk Error Interception Rate:  {pol['error_interception_rate']*100:.2f}%")

    print("\nGenerating publication figures...")
    plotter = PublicationPlotGenerator(output_dir="results/figures")
    plotter.generate_all_figures(results)

    # Export clean data for web dashboard
    dashboard_data_dir = "dashboard/data"
    os.makedirs(dashboard_data_dir, exist_ok=True)
    dashboard_file = os.path.join(dashboard_data_dir, "study_data.json")
    with open(dashboard_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Interactive dashboard data saved to {dashboard_file}")

    print(f"\n[DONE] Full 50,000 completion study completed in {time.time() - start_wall_time:.2f}s.")


if __name__ == "__main__":
    main()

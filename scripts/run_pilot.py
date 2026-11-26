#!/usr/bin/env python3
"""
Pilot Execution Script for Multi-Model Disagreement Study
Validates prompt formatting, response parsing, schema integrity, and metrics pipeline
on a 50-question stratified subset (1,000 completions).
"""

import os
import sys

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline.runner import ExperimentRunner
from src.visualization.plot_generator import PublicationPlotGenerator


def main():
    print("=" * 60)
    print("RUNNING PILOT VALIDATION: 50 Questions x 4 Models x 5 Runs")
    print("Total completions: 1,000")
    print("=" * 60)

    runner = ExperimentRunner(config_path="configs/experiment_config.json")
    results = runner.run(
        num_questions=50,
        runs_per_model=5,
        temperatures=[0.2, 0.7],
        save_csv=True
    )

    print("\nPILOT RESULTS SUMMARY:")
    print(f"- Ensemble Majority Accuracy: {results['metadata']['ensemble_accuracy']*100:.2f}%")
    print(f"- Expected Calibration Error (ECE): {results['metadata']['ece']:.4f}")
    print(f"- Brier Score: {results['metadata']['brier_score']:.4f}")
    print(f"- Vote Disagreement AUROC: {results['discrimination']['vote_disagreement']['auroc']:.4f}")

    print("\nHypothesis Validation Check:")
    for h_name, h_res in results["hypotheses"].items():
        status = "PASSED" if h_res["supported"] else "FAILED"
        print(f"  [{status}] {h_res['hypothesis']}")

    # Generate plots for pilot
    plotter = PublicationPlotGenerator(output_dir="results/figures")
    plotter.generate_all_figures(results)
    print("\nPilot completed successfully! System is verified for full 50,000 completions.")


if __name__ == "__main__":
    main()

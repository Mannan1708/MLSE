import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless scientific generation
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, Any


class PublicationPlotGenerator:
    """
    Generates high-resolution publication-quality scientific figures
    supporting the research deliverables in Section 11 of the proposal.
    """

    def __init__(self, output_dir: str = "results/figures"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        # Apply clean publication theme
        sns.set_theme(style="whitegrid", font="sans-serif")
        plt.rcParams.update({
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.titlesize": 14,
            "lines.linewidth": 2.2,
            "lines.markersize": 6
        })

    def generate_all_figures(self, study_data: Dict[str, Any]):
        """
        Generates all 6 core publication figures.
        """
        self.plot_error_by_disagreement_bin(study_data["disagreement_binning"])
        self.plot_roc_and_pr_curves(study_data["discrimination"])
        self.plot_diminishing_returns(study_data["diminishing_returns"])
        self.plot_selective_prediction(study_data["selective_prediction"])
        self.plot_domain_informativeness(study_data["categories"])
        self.plot_cost_reliability_pareto(study_data["cost_benefit_pareto"], study_data["decision_policy"])
        print(f"All 6 publication figures generated in {self.output_dir}")

    def plot_error_by_disagreement_bin(self, binned_stats):
        fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)

        bins = [b["bin"] for b in binned_stats]
        error_rates = [b["error_rate"] * 100 for b in binned_stats]
        counts = [b["count"] for b in binned_stats]

        color_err = "#d9534f"
        color_bar = "#337ab7"

        # Bar chart for sample counts
        ax2 = ax1.twinx()
        bars = ax2.bar(bins, counts, alpha=0.25, color=color_bar, label="Sample Count (N)")
        ax2.set_ylabel("Number of Questions (N)", color=color_bar)
        ax2.tick_params(axis="y", labelcolor=color_bar)
        ax2.grid(False)

        # Line plot for error rate
        line = ax1.plot(bins, error_rates, color=color_err, marker="o", linewidth=2.5, label="Empirical Error Rate (%)")
        ax1.set_xlabel("Model Vote Disagreement Bin (1 - max_c N_c / N)")
        ax1.set_ylabel("Error Probability (%)", color=color_err)
        ax1.tick_params(axis="y", labelcolor=color_err)
        ax1.set_ylim(0, 100)
        ax1.set_title("Figure 1: Error Probability vs. Model Disagreement Bin", pad=12)

        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "fig1_error_vs_disagreement.png")
        fig.savefig(filepath)
        plt.close(fig)

    def plot_roc_and_pr_curves(self, discrimination):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

        # ROC Curve
        for key, color, label in [
            ("vote_disagreement", "#1f77b4", "Vote Disagreement"),
            ("vote_entropy", "#ff7f0e", "Vote Entropy"),
            ("pairwise_disagreement", "#2ca02c", "Pairwise Disagreement")
        ]:
            if key in discrimination:
                res = discrimination[key]
                roc = res["roc_curve"]
                ax1.plot(roc["fpr"], roc["tpr"], color=color, label=f"{label} (AUC = {res['auroc']:.3f})")

        ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7, label="Chance (AUC = 0.500)")
        ax1.set_xlabel("False Positive Rate (1 - Specificity)")
        ax1.set_ylabel("True Positive Rate (Sensitivity / Error Recall)")
        ax1.set_title("ROC Curve: Error Discrimination")
        ax1.legend(loc="lower right", frameon=True)
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.02)

        # PR Curve
        for key, color, label in [
            ("vote_disagreement", "#1f77b4", "Vote Disagreement"),
            ("vote_entropy", "#ff7f0e", "Vote Entropy"),
            ("pairwise_disagreement", "#2ca02c", "Pairwise Disagreement")
        ]:
            if key in discrimination:
                res = discrimination[key]
                pr = res["pr_curve"]
                ax2.plot(pr["recall"], pr["precision"], color=color, label=f"{label} (AUPRC = {res['auprc']:.3f})")

        ax2.set_xlabel("Recall (Fraction of Errors Caught)")
        ax2.set_ylabel("Precision (Correctly Flagged Errors)")
        ax2.set_title("Precision-Recall Curve: Error Detection")
        ax2.legend(loc="upper right", frameon=True)
        ax2.set_xlim(-0.02, 1.02)
        ax2.set_ylim(-0.02, 1.02)

        fig.suptitle("Figure 2: Discrimination & Error Prediction Performance", fontsize=14, y=1.02)
        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "fig2_roc_pr_curves.png")
        fig.savefig(filepath, bbox_inches="tight")
        plt.close(fig)

    def plot_diminishing_returns(self, diminishing_returns):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

        ks = sorted([int(k) for k in diminishing_returns.keys()])
        accs = [diminishing_returns[k] * 100 for k in ks]

        ax.plot(ks, accs, marker="s", color="#2b5c8f", linewidth=2.5, markersize=7)
        ax.axhline(y=accs[0], linestyle=":", color="red", alpha=0.7, label=f"Single Model Baseline ({accs[0]:.1f}%)")
        ax.axhline(y=accs[-1], linestyle="--", color="green", alpha=0.7, label=f"Max Ensemble Accuracy ({accs[-1]:.1f}%)")

        for k, acc in zip(ks, accs):
            ax.annotate(f"{acc:.1f}%", (k, acc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

        ax.set_xlabel("Total Completions per Question (K = Models x Runs)")
        ax.set_ylabel("Majority Vote Accuracy (%)")
        ax.set_title("Figure 3: Accuracy vs. Completion Scaling (Diminishing Returns)", pad=12)
        ax.set_xticks(ks)
        ax.set_ylim(min(accs) - 5, max(accs) + 6)
        ax.legend(loc="lower right", frameon=True)

        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "fig3_diminishing_returns.png")
        fig.savefig(filepath)
        plt.close(fig)

    def plot_selective_prediction(self, selective_data):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

        covs = [c * 100 for c in selective_data["coverages"]]
        accs = [a * 100 for a in selective_data["selective_accuracies"]]
        risks = [r * 100 for r in selective_data["selective_risks"]]

        ax.plot(covs, accs, color="#2e7d32", label="Selective Accuracy (%)", linewidth=2.5)
        ax.plot(covs, risks, color="#c62828", linestyle="--", label="Selective Risk / Error Rate (%)", linewidth=2.2)

        ax.set_xlabel("Coverage (% of Questions Accepted without Escalation)")
        ax.set_ylabel("Performance Metric (%)")
        ax.set_title("Figure 4: Selective Prediction Risk-Coverage Trade-off", pad=12)
        ax.set_xlim(0, 105)
        ax.set_ylim(-2, 102)
        ax.legend(loc="center left", frameon=True)

        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "fig4_selective_risk_coverage.png")
        fig.savefig(filepath)
        plt.close(fig)

    def plot_domain_informativeness(self, category_metrics):
        fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

        categories = list(category_metrics.keys())
        aurocs = [category_metrics[c]["auroc"] for c in categories]
        accuracies = [category_metrics[c]["accuracy"] * 100 for c in categories]
        disagreements = [category_metrics[c]["mean_disagreement"] * 100 for c in categories]

        x = np.arange(len(categories))
        width = 0.28

        rects1 = ax.bar(x - width, aurocs, width, label="Error AUROC", color="#4575b4")
        rects2 = ax.bar(x, [a / 100 for a in accuracies], width, label="Domain Accuracy", color="#91bfdb")
        rects3 = ax.bar(x + width, [d / 100 for d in disagreements], width, label="Mean Disagreement", color="#fc8d59")

        ax.set_ylabel("Score / Proportion (0.0 - 1.0)")
        ax.set_title("Figure 5: Disagreement Informativeness Across Academic Domains", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.legend(loc="upper right", frameon=True)

        # Annotate AUROCs
        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "fig5_domain_informativeness.png")
        fig.savefig(filepath)
        plt.close(fig)

    def plot_cost_reliability_pareto(self, pareto_data, policy_eval):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

        costs = [p["total_effective_cost"] for p in pareto_data]
        errors = [p["error_rate"] * 100 for p in pareto_data]

        ax.plot(costs, errors, marker="o", color="#6a3d9a", linewidth=2.5, label="Pareto Frontier (Selective Policy)")

        # Mark 3-tier policy operational point
        pol_cost = policy_eval["relative_cost_index"]
        pol_err = (1.0 - policy_eval["post_policy_system_accuracy"]) * 100
        ax.scatter([pol_cost], [pol_err], color="red", s=140, zorder=5, label=f"3-Tier Operational Policy (Err={pol_err:.1f}%)")

        ax.set_xlabel("Relative Compute Cost Index (1.0 = Pure Single Inference)")
        ax.set_ylabel("System Residual Error Rate (%)")
        ax.set_title("Figure 6: Cost-Reliability Pareto Trade-off Frontier", pad=12)
        ax.legend(loc="upper right", frameon=True)

        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "fig6_cost_reliability_pareto.png")
        fig.savefig(filepath)
        plt.close(fig)

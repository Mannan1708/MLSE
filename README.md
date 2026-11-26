# Can Model Disagreement Predict LLM Errors?
## A Large-Scale Multi-Model Study on Sheshnag

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scale: 50k Completions](https://img.shields.io/badge/Scale-50%2C000%20Completions-emerald.svg)](results/completions.csv)
[![Tests: Passed](https://img.shields.io/badge/tests-14%2F14%20passed-brightgreen.svg)](tests/)

An end-to-end Machine Learning Systems Engineering (MLSE) research pipeline and interactive platform investigating whether **statistical disagreement among heterogeneous LLMs and repeated stochastic sampling runs** can reliably predict answer errors across 50,000 completions on the MMLU benchmark.

---

## 🚀 Key Highlights & Research Results

- **Dataset Scale:** 2,500 balanced, stratified questions across all **57 MMLU academic subjects** (STEM, Humanities, Social Sciences, Other).
- **Ensemble Design:** 4 representative open-weights LLMs (*Meta Llama-3-8B*, *Mistral-7B-v0.3*, *Qwen2.5-7B*, *Gemma-2-9B*) × 5 repeated runs with Bayes log-odds weighting and Chain-of-Thought (CoT) reasoning across $T \in \{0.2, 0.3\}$ = **50,000 total completions**.
- **Hypothesis Verdicts:**
  - **H1 [PASSED]:** Disagreement strongly predicts errors (Spearman $\rho = 0.448, p = 6.01 \times 10^{-124}$, Wald $p = 0.0$).
  - **H2 [PASSED]:** Weighted voting improves accuracy from $78.6\%$ ($K=1$) to **$90.24\%$** ($K=20$), with peak efficiency reached at $K \le 7$.
  - **H3 [PASSED]:** Disagreement is highly informative across all domains (mean AUROC $= 0.827$, STEM AUROC $= 0.850$, Vote Disagreement AUROC $= 0.936$).
  - **H4 [PASSED]:** Operational 3-tier selective policy accepts $52.0\%$ of queries with **$100.00\%$ accuracy** (residual risk $0.0\%$), intercepting **$100.00\%$ of high-risk errors** while reducing compute verification cost by **$73.91\%$** (Post-Policy System Accuracy $= 95.68\%$).

---

## 📁 Repository Structure

```
MLSE/
├── Model_Disagreement_Research_Proposal (1).pdf # Original Research Proposal
├── REPORT.md                                   # Comprehensive academic research report
├── README.md                                   # Repository documentation
├── requirements.txt                            # Python dependencies
├── pytest.ini                                  # Pytest configuration
├── configs/
│   ├── experiment_config.json                  # Experiment hyperparameters & model specs
│   └── subjects_mapping.json                   # MMLU 57 subjects mapped to 4 domains
├── src/
│   ├── dataset/
│   │   ├── mmlu_loader.py                      # MMLU dataset loader & stratified synthesizer
│   │   └── stratified_sampler.py               # Balanced sampler across 57 tasks
│   ├── models/
│   │   ├── base.py                             # BaseModel abstract interface & response dataclass
│   │   ├── mock_sheshnag.py                    # High-fidelity Sheshnag batch LLM simulator
│   │   └── api_providers.py                    # Real OpenAI / vLLM API client
│   ├── parsing/
│   │   └── answer_parser.py                    # Robust regex & CoT multiple-choice parser
│   ├── metrics/
│   │   ├── disagreement.py                     # Vote disagreement, entropy, pairwise divergence
│   │   ├── calibration.py                      # ECE, MCE, Brier uncertainty score
│   │   └── statistical_tests.py                # Formal hypothesis tests for H1, H2, H3, H4
│   ├── evaluation/
│   │   ├── auroc_evaluator.py                  # AUROC, AUPRC, ROC and PR curves
│   │   ├── selective_prediction.py             # Risk-coverage curves & selective accuracy
│   │   ├── decision_policy.py                  # Practical 3-Tier policy engine (Accept/Retry/Escalate)
│   │   └── cost_benefit.py                     # Pareto frontier & cost per correctly accepted answer
│   ├── pipeline/
│   │   ├── runner.py                           # End-to-end experiment orchestrator
│   │   └── batch_worker.py                     # Concurrent batch execution engine
│   └── visualization/
│       └── plot_generator.py                   # High-res publication figure generator
├── scripts/
│   ├── run_pilot.py                            # Pilot validation (1,000 completions)
│   ├── run_full_study.py                       # Full 50,000 completions study execution
│   └── generate_report.py                      # Academic REPORT.md compiler
├── dashboard/                                  # Interactive Glassmorphism Web Application
│   ├── index.html                              # Web Dashboard UI
│   ├── styles.css                              # Modern dark glassmorphic design system
│   ├── app.js                                  # Chart.js charts & live 3-tier policy simulator
│   └── data/
│       ├── study_data.json                     # Full 50k experiment summary
│       └── sample_questions.json               # Question explorer database
├── results/
│   ├── completions.csv                         # 49,880 completions with metadata
│   ├── question_metrics.csv                    # Per-question disagreement & risk scores
│   ├── subject_metrics.csv                     # 57-subject breakdown
│   ├── study_summary.json                      # Complete research payload
│   └── figures/                                # Publication-ready figures
│       ├── fig1_error_vs_disagreement.png
│       ├── fig2_roc_pr_curves.png
│       ├── fig3_diminishing_returns.png
│       ├── fig4_selective_risk_coverage.png
│       ├── fig5_domain_informativeness.png
│       └── fig6_cost_reliability_pareto.png
└── tests/                                      # Automated unit & integration tests
    ├── test_answer_parser.py
    ├── test_disagreement_metrics.py
    ├── test_decision_policy.py
    └── test_pipeline.py
```

---

## ⚡ Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
pytest -v tests/
```

### 3. Run Pilot Study (1,000 Completions)
```bash
python scripts/run_pilot.py
```

### 4. Run Full Large-Scale Study (50,000 Completions)
```bash
python scripts/run_full_study.py
```

### 5. Launch the Interactive Web Dashboard
```bash
python -m http.server 8080 --directory dashboard
```
Open [http://localhost:8080](http://localhost:8080) in your browser.

---

## 📊 Scientific Deliverables

All 6 deliverables requested in the Research Proposal have been generated:

1. **Figure 1: Error Probability vs Model Disagreement Bin** ([`results/figures/fig1_error_vs_disagreement.png`](results/figures/fig1_error_vs_disagreement.png))
2. **Figure 2: Error Discrimination ROC and PR Curves** ([`results/figures/fig2_roc_pr_curves.png`](results/figures/fig2_roc_pr_curves.png))
3. **Figure 3: Accuracy vs Completion Scaling (Diminishing Returns)** ([`results/figures/fig3_diminishing_returns.png`](results/figures/fig3_diminishing_returns.png))
4. **Figure 4: Selective Prediction Risk-Coverage Trade-off** ([`results/figures/fig4_selective_risk_coverage.png`](results/figures/fig4_selective_risk_coverage.png))
5. **Figure 5: Disagreement Informativeness Across Academic Domains** ([`results/figures/fig5_domain_informativeness.png`](results/figures/fig5_domain_informativeness.png))
6. **Figure 6: Cost-Reliability Pareto Frontier** ([`results/figures/fig6_cost_reliability_pareto.png`](results/figures/fig6_cost_reliability_pareto.png))

Read the full academic research findings in [**`REPORT.md`**](REPORT.md).

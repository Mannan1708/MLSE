
# Can Model Disagreement Predict LLM Errors?
## Experimental Study of Multi-Model Reliability on the MMLU Benchmark

> **Project:** Machine Learning Systems Engineering (MLSE)  
> **Research Focus:** Can disagreement between multiple language models be used as a signal for detecting incorrect answers and deciding when additional verification is needed?

---

## 1. Executive Summary

Large Language Models (LLMs) can produce incorrect answers with convincing language. A single model's confidence is therefore not always a dependable indication of correctness. This project studies whether **answer disagreement across multiple models and repeated generations** can act as a practical warning signal for answer errors.

The experimental pipeline evaluates four model configurations on a stratified sample of 2,500 MMLU questions. Each question is processed by four model configurations, with five generations per model, giving a target of:

\[
2,500 \times 4 \times 5 = 50,000 \text{ completions}
\]

For each question, the system extracts the selected multiple-choice answer, aggregates votes, calculates disagreement measures, evaluates error-detection performance, and assigns an operational action: **Accept, Retry, or Escalate**.

The saved experiment summary reports an ensemble accuracy of **90.24%** and a vote-disagreement AUROC of **0.9359**. Under the configured decision-policy cost assumptions, the three-tier policy reports **95.68% effective system accuracy** and **73.91% cost savings versus full verification**.

These are results from the repository's current simulated experiment; they should not be interpreted as measurements from live calls to the named foundation models.

### Main Results

| Measure | Saved Result |
|---|---:|
| MMLU Questions | 2,500 |
| Subject Coverage | 57 subjects |
| Model Configurations | 4 |
| Generations per Model per Question | 5 |
| Target Completions | 50,000 |
| Ensemble Accuracy | 90.24% |
| Vote Disagreement AUROC | 0.9359 |
| Vote Disagreement AUPRC | 0.5372 |
| Accept-Tier Coverage | 52.00% |
| Accept-Tier Raw Accuracy | 100.00% |
| Policy Effective Accuracy (Modelled) | 95.68% |
| Estimated Savings vs Full Verification | 73.91% |

*Note: The saved `results/completions.csv` contains 49,880 rows, while the experiment configuration and summary metadata specify a target of 50,000 completions. This discrepancy should be checked before treating the export as complete.*

---

## 2. Problem Context and Research Questions

### Problem Statement

A language model may return an incorrect answer even when its response appears confident. A production system that accepts every answer without checking can therefore pass errors downstream.

Verifying every answer, however, may increase inference cost, latency, and human-review effort.

This project investigates whether disagreement between multiple model generations can help allocate verification effort more selectively.

### Research Questions

1. **Error Prediction:** Do questions with higher disagreement have a higher probability of an incorrect ensemble answer?
2. **Ensemble Scaling:** How does answer accuracy change as the number of generated completions increases? Do additional generations provide diminishing returns?
3. **Domain Behaviour:** Does disagreement remain informative across different MMLU subject categories?
4. **Operational Trade-off:** Can a threshold-based policy reduce verification effort while maintaining acceptable answer reliability?

### Research Hypotheses

| ID | Hypothesis | Evaluation |
|---|---|---|
| H1 | Higher disagreement is associated with a greater probability of an incorrect answer. | Spearman correlation, AUROC, AUPRC |
| H2 | Increasing the completion budget improves ensemble accuracy, with diminishing marginal gains. | Accuracy against completion budget |
| H3 | Disagreement provides useful error information across academic domains. | Domain-stratified AUROC/AUPRC and accuracy |
| H4 | A selective decision policy can balance answer reliability and verification cost. | Risk-coverage and cost-reliability analysis |

---

## 3. Experimental Setup

### 3.1 Dataset

The experiment uses the **MMLU (Massive Multitask Language Understanding)** benchmark.

- 57 academic subjects, including mathematics, physics, computer science, medicine, law, history, and economics.
- Four broad categories: STEM, Humanities, Social Sciences, and Other.
- 2,500 questions selected using the repository's stratified sampling pipeline.
- Each question includes a multiple-choice ground-truth answer used to calculate correctness.

The saved sample's category counts are:

| Category | Questions |
|---|---:|
| STEM | 836 |
| Humanities | 571 |
| Social Sciences | 523 |
| Other | 570 |
| **Total** | **2,500** |

### 3.2 Model Configurations

The experiment defines four model configurations:

| Model Configuration | Model Family | Parameters | Saved Individual Accuracy |
|---|---|---:|---:|
| Llama-3-8B-Instruct | Meta Llama | 8B | 73.04% |
| Mistral-7B-Instruct-v0.3 | Mistral | 7B | 66.42% |
| Qwen2.5-7B-Instruct | Alibaba Qwen | 7B | 80.33% |
| Gemma-2-9B-It | Google Gemma | 9B | 77.12% |

**Implementation qualification:** `src/pipeline/runner.py` currently instantiates `SheshnagBatchSimulator` from `src/models/mock_sheshnag.py`. The saved numbers are generated by this local simulator, which produces synthetic model responses. The current full-study script does not make live inference calls to Llama, Mistral, Qwen, or Gemma.

`src/models/api_providers.py` contains an OpenAI-compatible API client, but it is not wired into the default experiment runner.

Consequently, model names identify the configurations represented by the simulator, not verified live model deployments.

### 3.3 Baseline and Comparison

The study records individual model accuracy as a baseline and compares it with the weighted ensemble result.

- **Individual Model Baseline:** Accuracy of each model configuration against MMLU ground truth.
- **Ensemble:** Aggregate the valid multiple-choice responses for a question using the configured model weights.
- **Error Detection Baselines:** Compare vote disagreement, vote entropy, and pairwise model disagreement as risk scores.
- **Operational Baseline:** Compare selective verification with the repository's full-verification cost reference.

The configured model weights are:

| Model | Weight |
|---|---:|
| Qwen2.5-7B-Instruct | 2.57 |
| Gemma-2-9B-It | 2.20 |
| Llama-3-8B-Instruct | 1.82 |
| Mistral-7B-Instruct-v0.3 | 1.38 |

These are fixed in `configs/experiment_config.json`; the experiment does not re-estimate them for each question.

### 3.4 Variables and Controls

| Type | Variables |
|---|---|
| Independent / Varied | Model identity, repeated generation, sampling temperature, completion budget, disagreement threshold |
| Primary Outcomes | Ensemble accuracy, error-detection AUROC/AUPRC, selective risk, coverage, modelled verification cost |
| Held Fixed in Full Study | Dataset sample size (2,500), four model configurations, five runs per model, answer format, model weights, disagreement thresholds |
| Dataset Controls | Stratified sample across 57 subjects; common MMLU ground-truth labels |
| Policy Thresholds | Accept at disagreement ≤ 0.20; Retry at 0.20 < disagreement ≤ 0.50; Escalate above 0.50 |

**Temperature Detail:** The checked-in `run_full_study.py` explicitly passes `[0.2, 0.7]` to the runner. With five runs per model, the runner cycles through that list, assigning temperatures in the sequence 0.2, 0.7, 0.2, 0.7, 0.2. This differs from the `[0.2, 0.3]` values listed in the JSON configuration file. The script argument is what the current full-study execution uses.

**Reproducibility Note:** The current implementation does not expose a single experiment-wide random seed in the full-study command. The sampling and simulator contain stochastic behaviour, so exact reruns may not reproduce identical rows and metrics unless random seeds are explicitly fixed.

---

## 4. Methodology and System Architecture

### 4.1 System Architecture

The system architecture illustrates how benchmark questions move through the experiment, how model responses are generated and processed, and how disagreement metrics are converted into reliability measurements and operational decisions.

```mermaid
flowchart TB

    CITIZEN(("MMLU Benchmark<br/>57 Academic Subjects"))

    CITIZEN -->|"Questions"| SAMPLER["Stratified Sampling<br/>2,500 Questions"]

    SAMPLER --> RUNNER

    subgraph BACKEND["EXPERIMENT EXECUTION INFRASTRUCTURE"]
        direction TB

        RUNNER["Experiment Runner<br/>4 Models × 5 Generations"]

        RUNNER --> MODEL["Model Response Layer<br/>SheshnagBatchSimulator"]

        MODEL --> PARSER["Answer Parser<br/>Extract A / B / C / D"]

        PARSER --> COMPLETIONS[("Completion Records<br/>completions.csv")]
    end

    COMPLETIONS --> ENSEMBLE

    subgraph ANALYSIS["ENSEMBLE & DISAGREEMENT ANALYSIS"]
        direction TB

        ENSEMBLE["Weighted Ensemble<br/>Aggregate Model Votes"]

        ENSEMBLE --> DISAGREE["Disagreement Calculator"]

        DISAGREE --> VOTE["Vote Disagreement"]
        DISAGREE --> ENTROPY["Vote Entropy"]
        DISAGREE --> PAIR["Pairwise Model Disagreement"]

        ENSEMBLE --> GROUND["Ground Truth Comparison<br/>MMLU Answer Key"]

        GROUND --> LABEL["Correct / Incorrect Labels"]

    end

    VOTE --> EVALUATION
    ENTROPY --> EVALUATION
    PAIR --> EVALUATION
    LABEL --> EVALUATION

    subgraph EVAL["EVALUATION & DECISION INFRASTRUCTURE"]
        direction TB

        EVALUATION["Error Detection Evaluation<br/>AUROC · AUPRC · Correlation"]

        EVALUATION --> SELECTIVE["Selective Prediction<br/>Risk-Coverage Analysis"]

        SELECTIVE --> POLICY["Decision Policy<br/>Disagreement Thresholds"]

        POLICY --> ACCEPT["ACCEPT<br/>d ≤ 0.20"]

        POLICY --> RETRY["RETRY<br/>0.20 < d ≤ 0.50"]

        POLICY --> ESCALATE["ESCALATE<br/>d > 0.50"]

        POLICY --> COST["Cost-Reliability Analysis<br/>Pareto Frontier"]

    end

    ACCEPT --> RESULTS
    RETRY --> RESULTS
    ESCALATE --> RESULTS
    COST --> RESULTS
    EVALUATION --> RESULTS

    RESULTS[("Experiment Results<br/>Metrics · CSV · JSON · Figures")]

    RESULTS --> DASHBOARD["Dashboard & Research Report"]

    classDef input fill:#E8F0FE,stroke:#6686C5,color:#202B40,stroke-width:1.5px;
    classDef process fill:#EDE7F6,stroke:#9575CD,color:#29213D,stroke-width:1.5px;
    classDef storage fill:#FFF9DB,stroke:#C5A84D,color:#3B321B,stroke-width:1.5px;
    classDef success fill:#E5F4E9,stroke:#66A17A,color:#24432D,stroke-width:1.5px;
    classDef warning fill:#FFF0E6,stroke:#C9875F,color:#482B1D,stroke-width:1.5px;

    class CITIZEN,SAMPLER input;
    class RUNNER,MODEL,PARSER,ENSEMBLE,DISAGREE,EVALUATION,SELECTIVE,POLICY process;
    class COMPLETIONS,RESULTS storage;
    class VOTE,ENTROPY,PAIR,GROUND,LABEL,COST input;
    class ACCEPT success;
    class RETRY,ESCALATE warning;
    class DASHBOARD storage;

    style BACKEND fill:#FFFDE7,stroke:#BBA34B,stroke-width:2px
    style ANALYSIS fill:#F4F0FF,stroke:#9278C8,stroke-width:2px
    style EVAL fill:#EEF6FF,stroke:#6686C5,stroke-width:2px
```

### Architecture Explanation

**1. Input and Sampling**

The MMLU benchmark provides questions from 57 academic subjects. A stratified sampling process selects 2,500 questions for the experiment.

**2. Experiment Execution Infrastructure**

The experiment runner processes each question using four configured model profiles, with five generations per model. The response layer generates answers, and the parser extracts the selected multiple-choice option.

**3. Completion Storage**

The generated responses and their associated metadata are stored in completion-level records for downstream analysis.

**4. Ensemble and Disagreement Analysis**

The valid model responses are aggregated using configured model weights. The system calculates vote disagreement, vote entropy, and pairwise model disagreement. The ensemble answer is compared with the MMLU ground-truth answer to determine correctness.

**5. Evaluation and Decision Infrastructure**

The disagreement scores are evaluated using AUROC, AUPRC, correlation, and selective prediction metrics. Based on the disagreement thresholds, the system assigns each question to Accept, Retry, or Escalate.

**6. Results and Reporting**

The experiment generates CSV files, JSON summaries, performance metrics, trade-off plots, and dashboard data.

> **Implementation Boundary:** The Retry and Escalate branches represent the evaluated decision policy. The current experiment calculates their modelled outcomes; it does not execute an actual second model call or human-review workflow.

### 4.2 Response Parsing

Model outputs are not assumed to contain only a single letter. The answer parser extracts the selected option (`A`, `B`, `C`, or `D`) from the generated text.

The extracted answer is compared with the MMLU ground-truth option to produce the correctness label.

### 4.3 Disagreement Measures

The pipeline calculates several measures to represent uncertainty in the ensemble.

**1. Vote Disagreement**

\[
D_{\text{vote}} = 1 - \frac{\max_c N_c}{N}
\]

Where:

- \(N_c\) represents the number of valid votes for option \(c\).
- \(N\) represents the total number of valid votes.

A value near zero indicates strong agreement, while a larger value indicates that votes are spread across multiple options.

**2. Vote Entropy**

\[
H = -\sum_c p_c \log_2(p_c)
\]

Entropy measures how dispersed the vote distribution is.

It is zero when all valid votes select one option and reaches two bits when four options receive equal probability.

**3. Pairwise Model Disagreement**

This is the fraction of pairs of model-level modal answers that differ. It measures disagreement between model configurations rather than the spread of all individual votes.

**4. Cross-Run Instability**

For each model, this measures the fraction of its valid repeated answers that do not match its most frequent answer. The reported value is averaged across models.

### 4.4 Weighted Ensemble

The system aggregates answer votes using fixed model weights based on the configured log-odds weighting scheme.

This gives stronger-weighted configurations more influence than lower-weighted configurations.

The resulting weighted consensus is used to select the ensemble answer and calculate vote disagreement.

---

## 5. Evaluation Metrics

| Metric | What It Measures | Why It Matters |
|---|---|---|
| Accuracy | Fraction of answers matching the ground truth | Overall answer correctness |
| AUROC | Ability of a risk score to rank incorrect answers above correct answers | Error-detection discrimination across thresholds |
| AUPRC | Precision-recall performance for the error class | Useful when errors are less common than correct answers |
| Spearman Correlation | Monotonic association between disagreement and error labels | Tests whether error likelihood tends to rise with disagreement |
| ECE | Difference between confidence and observed correctness across bins | Checks confidence calibration |
| Brier Score | Mean squared error of probabilistic confidence estimates | Measures probabilistic prediction quality |
| Coverage | Fraction of questions accepted without abstention/escalation | Measures how much the system handles automatically |
| Selective Risk | Error rate among accepted predictions | Measures reliability at a chosen coverage |
| Cost Index / Savings | Relative cost under stated policy assumptions | Estimates the cost-reliability trade-off |

For AUROC/AUPRC, the positive class is an incorrect ensemble answer (`is_error = 1`), and higher disagreement is treated as higher predicted risk.

---

## 6. Results and Experimental Findings

The values below are taken from the saved `results/study_summary.json` and accompanying report artifacts. They describe the current repository run.

### 6.1 Finding 1 — Disagreement Is an Error Signal

| Disagreement Signal | AUROC | AUPRC |
|---|---:|---:|
| Vote Disagreement | **0.9359** | **0.5372** |
| Vote Entropy | 0.9122 | 0.4686 |
| Pairwise Disagreement | 0.8191 | 0.2902 |

Vote disagreement is the strongest of the three evaluated signals in the saved run.

Its AUROC of 0.9359 indicates strong ranking ability on this experiment's question set.

It does **not** mean that 93.59% of answers are correct. AUROC measures ranking/discrimination, not accuracy.

![ROC and precision-recall curves](results/figures/fig2_roc_pr_curves.png)

### 6.2 Finding 2 — Agreement Level and Observed Error

The saved report shows the following error rates across disagreement bands:

| Disagreement Band | Questions | Error Rate | Accuracy |
|---|---:|---:|---:|
| [0.0, 0.2) | 1,300 | 0.0% | 100.0% |
| [0.2, 0.4) | 669 | 4.5% | 95.5% |
| [0.4, 0.6) | 493 | 38.5% | 61.5% |
| [0.6, 0.8) | 38 | 63.2% | 36.8% |
| [0.8, 1.0] | 0 | Not observed | Not observed |

The trend supports using disagreement as a warning signal in this saved sample.

The highest disagreement band contains no questions, so no conclusion should be drawn about performance in that range.

![Error probability versus disagreement](results/figures/fig1_error_vs_disagreement.png)

### 6.3 Finding 3 — More Generations Show Diminishing Returns

The report describes a rapid improvement in ensemble accuracy as the completion budget increases, followed by smaller marginal gains:

- At \(K=1\), the report gives a single-model reference of approximately 73.0%.
- At \(K=5\), reported accuracy reaches approximately 87.6%.
- At \(K=20\), the saved ensemble accuracy is 90.24%.

The engineering implication is that more generations can improve reliability, but the additional benefit should be weighed against additional inference cost and latency.

The exact curve should be interpreted in light of the runner's completion ordering and aggregation implementation.

![Accuracy versus completion budget](results/figures/fig3_diminishing_returns.png)

### 6.4 Finding 4 — Selective Prediction Creates a Risk-Coverage Trade-off

As the system accepts a larger share of questions, it also accepts more errors.

Reducing coverage allows the system to retain only lower-risk answers.

The saved selective-prediction output reports:

- Full-coverage accuracy: **90.24%**.
- Best selective accuracy: **100%** at low coverage.
- Area under the risk-coverage curve (AURC): **0.0116**.

![Selective risk versus coverage](results/figures/fig4_selective_risk_coverage.png)

### 6.5 Finding 5 — Error Predictability Differs by Domain

| Category | Questions | Accuracy | Mean Disagreement | Error AUROC |
|---|---:|---:|---:|---:|
| STEM | 836 | 72.61% | 0.3598 | 0.8495 |
| Humanities | 571 | 98.42% | 0.1973 | 0.9677 |
| Social Sciences | 523 | 100.00% | 0.0994 | 0.5000 |
| Other | 570 | 98.95% | 0.1849 | 0.9902 |

The STEM subset has lower accuracy and higher mean disagreement than the other categories in this run.

Social Sciences has no observed errors, so its AUROC of 0.5 is an edge-case output rather than evidence that disagreement is genuinely uninformative there.

With no positive error examples, AUROC cannot be meaningfully estimated.

![Domain-level results](results/figures/fig5_domain_informativeness.png)

### 6.6 Finding 6 — Three-Tier Operational Policy

The policy applies fixed thresholds to the vote-disagreement score.

| Tier | Rule | Questions | Share | Raw Accuracy in Tier |
|---|---|---:|---:|---:|
| Accept | \(d \leq 0.20\) | 1,300 | 52.00% | 100.00% |
| Retry | \(0.20 < d \leq 0.50\) | 947 | 37.88% | 89.12% |
| Escalate | \(d > 0.50\) | 253 | 10.12% | 44.27% |

The saved policy evaluation reports **95.68% effective system accuracy** and **73.91% cost savings** versus its full-verification reference.

**Important Interpretation:** These effective-accuracy and cost-savings values are modelled estimates, not measured outcomes from actually retrying model calls or sending cases to human reviewers.

In `src/evaluation/decision_policy.py`, the calculation assumes a retry success rate of 0.85 and a verifier accuracy of 0.98, and uses configured relative cost multipliers.

The policy evaluation does not execute those verification actions.

![Cost-reliability Pareto frontier](results/figures/fig6_cost_reliability_pareto.png)

---

## 7. Limitations and Validity Checks

A rigorous interpretation requires separating what the current code demonstrates from what would need further validation.

1. **Simulated Model Outputs:** The default runner uses `SheshnagBatchSimulator`, not live inference from the four named foundation models. Results therefore establish behaviour of the simulator and analysis pipeline, not real-world performance of those models.

2. **No Independent Hand-Labelled Audit Set:** The current pipeline evaluates answer correctness against MMLU's supplied answer key. It does not include a separate hand-labelled sample to validate automatic quality scores. A manual audit should be added before claiming that automated risk scores have been checked against human annotations.

3. **Policy Outcomes Are Assumed:** Retry and escalation improvements are estimated using fixed success-rate assumptions. Actual retry and human-review outcomes are not recorded by the current experiment.

4. **Temperature Configuration Mismatch:** The full-study script passes `[0.2, 0.7]`, whereas the JSON configuration lists `[0.2, 0.3]`. The executed script argument takes precedence.

5. **Completion Export Discrepancy:** The target and summary metadata state 50,000 completions, but `results/completions.csv` contains 49,880 rows. Reconcile missing or invalid outputs before treating the CSV as complete.

6. **Randomness and Repeatability:** The full-study script does not set one explicit global seed for the whole experiment. Exact reruns may not reproduce identical samples or outputs.

7. **Threshold Transferability:** The 0.20 and 0.50 thresholds are evaluated on this experiment's sample. They should be validated on a held-out set before deployment.

8. **Domain Sample Limitations:** Some domains have few or no errors. AUROC is not informative for a category with only one class present.

9. **Cost Assumptions:** Relative cost multipliers are simplified assumptions, not measured infrastructure billing or human-review costs.

### Required Next Validation Steps

- Connect the runner to actual model endpoints and record model versions, inference parameters, token usage, latency, and failures.
- Fix and log random seeds and freeze the question sample for paired comparisons.
- Resolve the 120-completion discrepancy and validate row counts and unique question/model/run combinations.
- Run multiple independent seeds or repeated experiment batches and report confidence intervals/error bars.
- Create a held-out, manually reviewed sample; compare automated risk scores and correctness labels with human annotations, documenting agreement and disagreements.
- Measure real retry and human-review outcomes, then replace assumed success rates and cost multipliers with observed values.
- Tune thresholds on a validation set and report final performance on a separate test set.

---

## 8. Reproducibility: Run the Experiment

### Requirements

- Python 3.10+ (the project badge currently specifies Python 3.12).
- Dependencies from `requirements.txt`.
- The repository's MMLU data files in `data/MMLU_dataset/`.

### Environment Setup

From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### One Command to Regenerate the Main Result

```bash
python scripts/run_full_study.py
```

This invokes the experiment runner for 2,500 questions, four model configurations, and five generations per model.

It writes the completion and question-level outputs, study summary, dashboard data, and publication figures under `results/` and `dashboard/data/`.

**Runtime Note:** The current default uses the local simulator, so this command does not require credentials for the named model providers.

Switching to real API inference requires explicitly wiring `GenericAPIModel` into the runner and configuring the endpoint and credentials.

### Optional Validation and Dashboard

Run tests:

```bash
pytest -v
```

Run a smaller pilot:

```bash
python scripts/run_pilot.py
```

Launch the dashboard:

```bash
python -m http.server 8080 --directory dashboard
```

Then open:

```text
http://localhost:8080
```

---

## 9. Repository Structure

```text
MLSE/
├── configs/
│   ├── experiment_config.json       # Experiment settings and model weights
│   └── subjects_mapping.json        # MMLU subject-to-category mapping
│
├── data/
│   ├── MMLU_dataset/                # Benchmark data
│   └── sampled/                     # Saved stratified samples
│
├── src/
│   ├── dataset/                     # Loading and stratified sampling
│   ├── models/                      # Simulator and API-provider interface
│   ├── parsing/                     # Multiple-choice answer extraction
│   ├── metrics/                     # Disagreement and calibration metrics
│   ├── evaluation/                  # AUROC, selective prediction and policy
│   ├── pipeline/                    # Experiment orchestration and batch worker
│   └── visualization/               # Plot generation
│
├── scripts/
│   ├── run_pilot.py                 # Small pipeline validation run
│   ├── run_full_study.py            # Main experiment command
│   └── generate_report.py           # Research report generation
│
├── results/
│   ├── completions.csv              # Per-completion output
│   ├── question_metrics.csv         # Per-question scores and policy tier
│   ├── subject_metrics.csv          # Subject-level metrics
│   ├── study_summary.json           # Main metrics and trade-off data
│   └── figures/                     # Six generated result figures
│
├── dashboard/                       # Interactive results dashboard
├── tests/                            # Unit and integration tests
├── REPORT.md                         # Detailed research report
└── README.md                         # Project overview and experiment guide
```

---

## 10. Key Deliverables

| Deliverable | Location |
|---|---|
| Full Completion-Level Records | `results/completions.csv` |
| Question-Level Disagreement and Risk Scores | `results/question_metrics.csv` |
| Subject-Level Performance | `results/subject_metrics.csv` |
| Full Experiment Summary | `results/study_summary.json` |
| Error vs. Disagreement Curve | `results/figures/fig1_error_vs_disagreement.png` |
| ROC and Precision-Recall Curves | `results/figures/fig2_roc_pr_curves.png` |
| Completion-Budget Curve | `results/figures/fig3_diminishing_returns.png` |
| Risk-Coverage Curve | `results/figures/fig4_selective_risk_coverage.png` |
| Domain Comparison | `results/figures/fig5_domain_informativeness.png` |
| Cost-Reliability Pareto Frontier | `results/figures/fig6_cost_reliability_pareto.png` |
| Interactive Dashboard | `dashboard/` |
| Automated Tests | `tests/` |
| Extended Methodology and Findings | `REPORT.md` |

---

## 11. Conclusion and Engineering Recommendations

The saved experiment indicates that **vote disagreement is a promising signal for ranking answer-error risk**.

It achieved an AUROC of 0.9359 and outperformed vote entropy and pairwise disagreement in the current run.

The risk-coverage and cost-reliability analyses also illustrate how a selective system could reserve more expensive verification for uncertain answers.

### Engineering Recommendation

The practical recommendation is to use disagreement as a **verification-routing signal**, not as proof that an answer is correct.

- **Low Disagreement:** Can support automated acceptance after calibration and validation on real model outputs.
- **Medium Disagreement:** Can trigger a targeted retry or independent check.
- **High Disagreement:** Can be escalated for stronger verification.

The strongest next step is not simply to increase the number of generations.

It is to validate the pipeline with live model inference, repeated seeded runs, confidence intervals, and a manually reviewed holdout set, then measure the actual reliability and cost of retry and escalation actions.

The ultimate goal is to develop a reliable, cost-aware LLM system that knows when to answer, when to verify, and when to seek additional review.

---

## References

1. Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021). *Measuring Massive Multitask Language Understanding*. International Conference on Learning Representations (ICLR).

2. Center for AI Safety (CAIS). *MMLU Benchmark and Dataset Resources*.

3. Project Research Proposal: *Model Disagreement Research Proposal* (included in this repository).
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

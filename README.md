# Neural Network-Based Financial Fraud Detection

> Group Project — **Neural Networks**, Fall 2026
> Azerbaijan State Oil and Industry University (ASOIU)
> Topic #14: *Classify suspicious financial transactions under severe class imbalance.*

[![CI](https://github.com/ruslanemrahov/neural-network-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ruslanemrahov/neural-network-fraud-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 1. Problem statement

Payment fraud is a **needle-in-a-haystack** problem: fewer than **0.2%** of transactions
are fraudulent, yet each missed fraud is expensive and each false alarm annoys a real
customer. Because of this extreme imbalance, plain *accuracy* is meaningless — a model
that predicts "legitimate" for everything already scores ~99.8%.

| | |
|---|---|
| **Input** | A single transaction: time, amount, and 28 anonymised features `V1…V28`. |
| **Output** | A fraud-risk score in `[0, 1]` and a binary decision at a tuned threshold. |
| **Target users** | Bank fraud-operations / SOC analysts who triage flagged transactions. |
| **Success criteria** | High **recall** on fraud while keeping **precision** usable; we optimise **PR-AUC**, not accuracy. |

## 2. Approach

We build and compare three families of models:

1. **Baselines** (scikit-learn): Logistic Regression and Random Forest with class weights.
2. **Supervised MLP** (PyTorch): feed-forward net with a class-weighted / focal loss.
3. **Autoencoder** (PyTorch): trained *only on legitimate* transactions; fraud is detected
   as **high reconstruction error** (unsupervised anomaly detection).

The team also ships what a real deployment needs beyond a notebook:

- a **red-team** module that crafts adversarial transactions to probe evasion and
  documents failure cases;
- a **blue-team monitoring** module with threshold tuning, PSI-based data-drift
  detection and alerting;
- an interactive **Streamlit demo** for fraud-risk scoring on non-sensitive sample data.

## 3. Dataset

We target the public, anonymised **Credit Card Fraud Detection** dataset
(ULB Machine Learning Group, distributed via Kaggle). Features `V1…V28` are the result
of a PCA transform applied by the publishers to protect confidentiality; only `Time`
and `Amount` are raw. See [`data/README.md`](data/README.md) for citation, licence notes
and download instructions.

> **The repository runs without the download.** If `data/creditcard.csv` is absent, every
> script falls back to a **synthetic generator** (`data/generate_synthetic.py`) that
> reproduces the same schema and class imbalance, so training, evaluation and the demo
> all work out of the box on non-sensitive data.

## 4. Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate non-sensitive sample data (skip if you placed creditcard.csv in data/)
python -m data.generate_synthetic

# 3. Train every model (baselines + MLP + autoencoder)
python -m src.train --model all

# 4. Evaluate on the held-out test set and write metrics + plots
python -m src.evaluate

# 5. Launch the interactive demo
streamlit run app/streamlit_app.py
```

### Red-team & monitoring

```bash
python -m redteam.attack_simulation      # adversarial evasion + failure cases
python -m monitoring.drift_monitor       # PSI data-drift report
```

## 5. Results (summary)

Metrics are written to `outputs/metrics.json` and plots to `reports/figures/`.
The headline metric is **PR-AUC (Average Precision)**. Held-out test set
(12,000 rows, 36 frauds) on the synthetic benchmark (seed 42):

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|-------|:------:|:-------:|:---------:|:------:|:--:|
| **MLP (ours)** | **0.648** | 0.989 | 0.714 | 0.417 | 0.526 |
| Logistic Regression (baseline) | 0.624 | 0.989 | 0.739 | 0.472 | 0.576 |
| Random Forest (baseline) | 0.494 | 0.992 | 0.714 | 0.278 | 0.400 |
| Autoencoder (ours) | 0.075 | 0.916 | 0.112 | 0.472 | 0.181 |

The **MLP wins on PR-AUC**. Note the random forest has the *highest* ROC-AUC yet a
much *lower* PR-AUC — a reminder that under 0.3% prevalence ROC-AUC flatters a
model and **PR-AUC is the metric that matters**. Full analysis, adversarial
robustness and monitoring results are in
[`reports/technical_report.md`](reports/technical_report.md).

> Numbers depend on the dataset (real vs. synthetic) and seed; rerun
> `python -m src.train --model all && python -m src.evaluate` to reproduce.

## 6. Repository layout

```
.
├── config.yaml              # single source of truth for all hyperparameters
├── data/                    # dataset docs + synthetic generator (no raw data committed)
├── src/
│   ├── data/                # preprocessing, splits, torch Dataset
│   ├── models/              # baseline, MLP, autoencoder
│   ├── utils/               # metrics, plotting, seeding
│   ├── train.py             # training entry point
│   └── evaluate.py          # evaluation + threshold selection
├── redteam/                 # adversarial attacks & failure-case analysis  (Ruslan)
├── monitoring/              # drift detection & alerting                    (Cosqun)
├── app/                     # Streamlit fraud-risk scoring demo             (Elmar)
├── notebooks/               # exploratory data analysis
├── tests/                   # unit tests (pytest)
├── reports/                 # technical report & innovation brief
└── .github/workflows/       # CI
```

## 7. Team & contributions

This is a **neural-networks** project, so every member worked on the ML/NN core;
the role in italics only reflects which part each person led.

| Member | Background | Led on |
|--------|------------|--------|
| **Xaliq Qemberli** | *AI Engineer* | Data pipeline, neural architectures (MLP, autoencoder), training loop |
| **Cosqun Murselov** | *Blue Teamer* | Metrics (PR-AUC), evaluation & baseline comparison, drift monitoring & alerting |
| **Ruslan Amrahov** | *Red Teamer* | EDA, imbalance/focal losses, adversarial robustness & failure cases |
| **Elmar Huseyinli** | *Full-stack Developer* | Baselines, demo app, packaging, CI/CD |

Full statement in [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

## 8. Responsible use

This is an academic prototype. It uses only legally obtainable, anonymised data and makes
**no claim of safety-critical deployment readiness**. Any generative-AI assistance used
during development is disclosed in the technical report, per the course's academic-integrity
policy. See [`reports/technical_report.md`](reports/technical_report.md).

## License

MIT — see [`LICENSE`](LICENSE).

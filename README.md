<div align="center">

# 🛡️ Neural Network-Based Financial Fraud Detection

**Detecting rare fraudulent transactions under severe class imbalance — with neural networks, adversarial testing and production monitoring.**

Group project · *Neural Networks* · Fall 2026 · Azerbaijan State Oil and Industry University (ASOIU)
Topic #14 — *Classify suspicious financial transactions under severe class imbalance.*

[![CI](https://github.com/ruslanemrahov/neural-network-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ruslanemrahov/neural-network-fraud-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-f7931e)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-19%20passing-brightgreen)

</div>

---

## 📑 Table of contents

1. [What this project does](#-what-this-project-does)
2. [Why it is hard](#-why-it-is-hard)
3. [Key features](#-key-features)
4. [System architecture](#-system-architecture)
5. [Technology stack](#-technology-stack)
6. [Repository layout](#-repository-layout)
7. [Dataset](#-dataset)
8. [Quickstart](#-quickstart)
9. [The models](#-the-models)
10. [Results](#-results)
11. [Adversarial robustness (red-team)](#-adversarial-robustness-red-team)
12. [Monitoring (blue-team)](#-monitoring-blue-team)
13. [Interactive demo](#-interactive-demo)
14. [Testing & CI](#-testing--ci)
15. [Responsible use](#-responsible-use)
16. [Team](#-team--contributions)

---

## 🎯 What this project does

This is an **end-to-end fraud-detection system**, not just a single model. Given a
payment transaction, it produces a **fraud-risk score in `[0, 1]`** and a
`FRAUD` / `LEGIT` decision at a tunable threshold. Around that core model it adds
everything a real deployment needs:

| Stage | What happens |
|-------|--------------|
| **Train** | Learns four models (MLP, autoencoder, + two baselines) on imbalanced data |
| **Evaluate** | Compares them with imbalance-aware metrics, curves and failure cases |
| **Attack** | Red-teams the neural net with adversarial evasion to measure robustness |
| **Monitor** | Detects data drift (PSI) and turns scores into a ranked analyst alert queue |
| **Demo** | An interactive Streamlit app for single- and batch-transaction scoring |

> **Input:** `Time`, `Amount`, and 28 anonymised PCA features `V1…V28`.
> **Output:** a calibrated fraud-risk score and a decision.
> **User:** a fraud-operations analyst triaging a queue of flagged transactions.

## 🧩 Why it is hard

Fraud is a **needle-in-a-haystack** problem — well under **0.3%** of transactions
are fraudulent. Two facts drive every design choice:

- **Accuracy is useless.** A model that always predicts "legitimate" scores
  ~99.7% accuracy and catches *zero* fraud. We optimise **PR-AUC (Average
  Precision)** and **recall at a usable precision** instead.
- **Errors are asymmetric.** A missed fraud is expensive; a false alarm wastes
  analyst time. The decision threshold is chosen deliberately on validation data
  and exposed as a knob.

## ✨ Key features

- 🧠 **Two neural networks** — a supervised **MLP** and an unsupervised
  **autoencoder** — plus strong **classical baselines** behind one shared
  interface.
- ⚖️ **Imbalance-first** — class-weighted / focal loss, stratified splits,
  PR-AUC-centred evaluation, threshold selection on validation only.
- 🔒 **Leakage-safe pipeline** — the scaler is fit on training data only.
- 🗡️ **Adversarial red-team** — FGSM & PGD evasion attacks quantify how easily the
  model is fooled.
- 📡 **Production monitoring** — PSI data-drift alerts + a severity-ranked alert
  queue with queue-precision reporting.
- 🖥️ **Interactive demo** — a Streamlit app for live scoring.
- 🔁 **Fully reproducible** — a synthetic data generator means the whole project
  runs with **no dataset download**. CI runs tests + a smoke train/evaluate.

## 🏗️ System architecture

```text
             ┌──────────────────────────────┐
             │  Raw transactions            │
             │  Time, V1..V28, Amount       │
             └───────────────┬──────────────┘
                             │
                             ▼
             ┌──────────────────────────────┐
             │  Preprocess                  │
             │   • stratified split         │
             │   • scale Time / Amount      │
             │   • fit on TRAIN only        │
             └───────────────┬──────────────┘
                             │  Train
          ┌──────────────────┼───────────────────┐
          ▼                  ▼                    ▼
   ┌─────────────┐    ┌─────────────┐     ┌────────────────┐
   │  Baselines  │    │     MLP     │     │  Autoencoder   │
   │ LogReg · RF │    │ weighted/   │     │  legit-only    │
   │             │    │ focal BCE   │     │ (anomaly)      │
   └──────┬──────┘    └──────┬──────┘     └───────┬────────┘
          └──────────────────┼────────────────────┘
                             ▼
             ┌──────────────────────────────┐
             │  Evaluate                    │
             │  PR-AUC · ROC · P/R/F1       │
             │  curves · failure cases      │
             └──────────────────────────────┘
                             │   best model = MLP
          ┌──────────────────┼───────────────────┐
          ▼                  ▼                    ▼
   ┌─────────────┐    ┌─────────────┐     ┌────────────────┐
   │  Red-team   │    │ Monitoring  │     │  Streamlit     │
   │ FGSM / PGD  │    │ PSI drift · │     │  demo          │
   │  evasion    │    │ alert queue │     │  (scoring UI)  │
   └─────────────┘    └─────────────┘     └────────────────┘
```

Data flows top-to-bottom: raw transactions are preprocessed once, four models are
trained and compared, and the best supervised model (the MLP) feeds the
red-team, monitoring and demo stages.

## 🛠️ Technology stack

| Layer | Technology | Why |
|-------|------------|-----|
| **Language** | Python 3.10+ | Standard for ML; rich ecosystem |
| **Deep learning** | **PyTorch 2.1+** | Defines the MLP & autoencoder; gradients also power the red-team attacks |
| **Classical ML** | **scikit-learn 1.3+** | Baselines (LogReg, RandomForest), metrics, splits, scalers |
| **Data** | **pandas**, **NumPy**, **SciPy** | Data wrangling and numerics |
| **Visualisation** | **matplotlib**, **seaborn** | PR/ROC curves, learning curves, confusion matrix |
| **Demo app** | **Streamlit 1.30+** | Zero-boilerplate interactive web UI |
| **Persistence** | **joblib**, `torch.save` | Saving preprocessor, sklearn and neural models |
| **Config** | **PyYAML** | Single `config.yaml` drives every script |
| **Testing / CI** | **pytest**, **GitHub Actions** | 19 unit tests + smoke pipeline on every push |

**Techniques:** stratified sampling · RobustScaler · `BCEWithLogitsLoss` with
`pos_weight` · Focal Loss (Lin et al., 2017) · reconstruction-error anomaly
detection · PR-AUC / Average Precision · FGSM (Goodfellow et al., 2015) & PGD
(Madry et al., 2018) · Population Stability Index (PSI).

## 📁 Repository layout

```
.
├── config.yaml              # single source of truth for all hyperparameters
├── data/
│   ├── generate_synthetic.py   # synthetic dataset (same schema & imbalance)
│   └── README.md               # real-dataset citation, licence & download
├── src/
│   ├── data/                # preprocessing, splits, torch Dataset
│   ├── models/              # baseline.py · mlp.py · autoencoder.py · losses.py
│   ├── utils/               # metrics.py · plots.py · common.py
│   ├── train.py             # train every model
│   └── evaluate.py          # test-set metrics, comparison, plots, examples
├── redteam/                 # adversarial.py · attack_simulation.py   (evasion)
├── monitoring/              # drift_monitor.py · alerting.py          (drift/alerts)
├── app/streamlit_app.py     # interactive demo
├── notebooks/               # exploratory data analysis
├── tests/                   # 19 pytest unit tests
├── reports/                 # technical_report.md · innovation_brief.md · figures/
└── .github/workflows/ci.yml # CI
```

## 💾 Dataset

The target benchmark is the public, anonymised **Credit Card Fraud Detection**
dataset (ULB — 284,807 transactions, 492 frauds = 0.172%). Features `V1…V28` are
PCA components released by the publishers to protect privacy. It is **not
redistributed** here (ODbL licence) — see [`data/README.md`](data/README.md) to
download it.

> 🧪 **No download required.** If `data/creditcard.csv` is absent, every script
> falls back to [`data/generate_synthetic.py`](data/generate_synthetic.py), which
> reproduces the same schema and a realistic **0.30% fraud rate** on fully
> synthetic, non-sensitive data — so training, evaluation and the demo all work
> out of the box.

## 🚀 Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Create non-sensitive sample data (skip if you downloaded creditcard.csv)
python -m data.generate_synthetic

# 3. Train everything (baselines + MLP + autoencoder)
python -m src.train --model all

# 4. Evaluate on the held-out test set -> metrics + plots
python -m src.evaluate

# 5. Launch the interactive demo  ->  http://localhost:8501
streamlit run app/streamlit_app.py
```

Optional analyses:

```bash
python -m redteam.attack_simulation    # adversarial evasion + failure cases
python -m monitoring.drift_monitor     # PSI data-drift report
python -m monitoring.alerting          # analyst alert queue
```

## 🧠 The models

| Model | Type | How it works |
|-------|------|--------------|
| **Logistic Regression** | baseline | Linear, `class_weight="balanced"`; interpretable reference |
| **Random Forest** | baseline | Non-linear tabular ensemble; a strong bar to clear |
| **MLP** | neural, supervised | `[64,32,16]` + BatchNorm + Dropout → 1 logit; trained with `pos_weight`-weighted BCE (focal optional) and early stopping on validation PR-AUC |
| **Autoencoder** | neural, unsupervised | Encoder `[20,14,7]`; trained on **legit only** → fraud = high reconstruction error, calibrated to a `[0,1]` anomaly score |

All four share one interface — `predict_proba(X) → P(fraud)` — so evaluation,
monitoring and the demo treat them identically.

## 📊 Results

Held-out **test set** (12,000 rows, 36 frauds), synthetic benchmark, seed 42.
Primary metric: **PR-AUC**.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|-------|:------:|:-------:|:---------:|:------:|:--:|
| **🏆 MLP (ours)** | **0.648** | 0.989 | 0.714 | 0.417 | 0.526 |
| Logistic Regression | 0.624 | 0.989 | 0.739 | 0.472 | 0.576 |
| Random Forest | 0.494 | 0.992 | 0.714 | 0.278 | 0.400 |
| Autoencoder (ours) | 0.075 | 0.916 | 0.112 | 0.472 | 0.181 |

**Takeaways**

- 🏆 The **supervised MLP wins** on PR-AUC (0.648), ahead of the baselines.
- ⚠️ The random forest has the **highest ROC-AUC yet the lowest PR-AUC** — a vivid
  reminder that under 0.3% prevalence, **ROC-AUC flatters a model** and PR-AUC is
  the metric that reflects an analyst's real experience.
- 📉 The autoencoder is weak here (fraud overlaps "normal" rather than being an
  extreme outlier) but remains useful for catching *novel* patterns without labels.

Plots live in [`reports/figures/`](reports/figures/); the full write-up is in
[`reports/technical_report.md`](reports/technical_report.md).

## 🗡️ Adversarial robustness (red-team)

A fraud detector is an **adversarial** system — the fraudster actively tries to
look legitimate. We attack the trained MLP's true frauds with white-box evasion:

| Attack | ε | Detection rate | Evasion rate |
|--------|:--:|:-------------:|:------------:|
| *(clean)* | – | 0.417 | – |
| FGSM | 0.05 | 0.361 | 0.639 |
| FGSM | 0.20 | 0.222 | 0.778 |
| FGSM | 1.00 | 0.000 | 1.000 |
| PGD (20 steps) | 0.30 | 0.139 | 0.861 |

**All 36 test frauds** became evadable with a median perturbation of only
**ε = 0.05** standardised units. The model is accurate but **not robust** — a
concrete argument against deploying a single undefended classifier.

## 📡 Monitoring (blue-team)

- **Drift detection (PSI).** `monitoring/drift_monitor.py` compares live traffic to
  the training distribution feature-by-feature. On deliberately drifted traffic it
  fires correctly: max **PSI = 2.00** on `V10` → **ALERT**.
- **Alerting.** `monitoring/alerting.py` turns scores into a severity-ranked queue:
  21 alerts from 12,000 transactions (0.18% alert rate) with **queue precision
  0.71** — a short, mostly-correct review list.

## 🖥️ Interactive demo

```bash
streamlit run app/streamlit_app.py     # then open http://localhost:8501
```

- **🔍 Single transaction** — enter `Time`, `Amount` and (optionally) the PCA
  features; get a risk score, gauge and decision.
- **📦 Batch scoring** — upload a CSV (or load the bundled sample); the app scores
  every row, ranks by risk, highlights alerts and offers a scored-CSV download.
- Pick the model and tune the threshold live in the sidebar.

## 🧪 Testing & CI

```bash
pytest -q        # 19 unit tests: metrics, preprocessing, models, attacks, drift
```

[GitHub Actions](.github/workflows/ci.yml) runs the test suite **and** a smoke
train + evaluate on every push/PR to `main`.

## ⚖️ Responsible use

Academic prototype. Uses only legally obtainable, anonymised or synthetic data,
protects privacy, and makes **no claim of safety-critical deployment readiness**.
Generative-AI assistance used during development is disclosed in
[§10 of the technical report](reports/technical_report.md).

## 👥 Team & contributions

This is a **neural-networks** project, so every member worked on the ML/NN core;
the background in italics only reflects which part each person led.

| Member | Background | Led on |
|--------|------------|--------|
| **Xaliq Qemberli** | *AI Engineer* | Data pipeline, MLP & autoencoder, training loop |
| **Cosqun Murselov** | *Blue Teamer* | Metrics (PR-AUC), evaluation & comparison, drift & alerting |
| **Ruslan Amrahov** | *Red Teamer* | EDA, imbalance/focal losses, adversarial robustness |
| **Elmar Huseyinli** | *Full-stack Developer* | Baselines, demo app, packaging, CI/CD |

Full statement in [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

---

<div align="center">

**License:** [MIT](LICENSE) · Built for ASOIU Neural Networks, Fall 2026

</div>

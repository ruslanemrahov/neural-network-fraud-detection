# Neural Network-Based Financial Fraud Detection — Technical Report

**Course:** Neural Networks, Fall 2026 — Azerbaijan State Oil and Industry University
**Team:** Ruslan Amrahov, Cosqun Murselov, Xaliq Qemberli, Elmar Huseyinli
**Topic #14:** Classify suspicious financial transactions under severe class imbalance.

---

## 1. Problem formulation

Card-payment fraud is a rare-event detection problem. In realistic data the
positive (fraud) class is well under **0.2–0.3%** of all transactions. Two
consequences shape every decision in this project:

1. **Accuracy is meaningless.** A model that labels everything "legitimate"
   already reaches ~99.7% accuracy while catching zero fraud. We therefore judge
   models primarily by **PR-AUC (Average Precision)** and by **recall at a usable
   precision**, not accuracy.
2. **Errors are asymmetric.** A missed fraud (false negative) is costly; a false
   alarm (false positive) wastes analyst time and annoys customers. The operating
   threshold must be chosen deliberately, and we expose it as a tunable knob.

**Input:** one transaction — `Time`, `Amount`, and 28 anonymised PCA features
`V1…V28`. **Output:** a fraud-risk score in `[0,1]` plus a binary decision at a
chosen threshold. **Target users:** fraud-operations analysts who triage a queue
of flagged transactions. **Success criteria:** maximise PR-AUC; achieve useful
recall while keeping the alert queue precise enough to be actionable.

## 2. Related work

The canonical public benchmark is the ULB credit-card fraud dataset (Dal Pozzolo
et al., 2015), where features are PCA-anonymised. Standard practice combines
resampling or cost-sensitive learning with tree ensembles or neural networks.
Two ideas directly inform our design: **cost-sensitive / focal losses** (Lin et
al., 2017) that keep a network from being swamped by the majority class, and
**autoencoder-based anomaly detection**, which learns the "normal" manifold and
flags poorly-reconstructed points as suspicious. We additionally treat the model
adversarially (Goodfellow et al., 2015; Madry et al., 2018), because a real
fraudster actively tries to look legitimate.

## 3. Data

**Primary dataset.** The ULB credit-card dataset (schema `Time, V1…V28, Amount,
Class`). We do **not** redistribute it (ODbL); it is downloaded on demand — see
`data/README.md`.

**Reproducible fallback.** So the whole project runs with no download, we built a
synthetic generator (`data/generate_synthetic.py`) that reproduces the real schema
and a realistic **0.30% fraud rate** (180 frauds in 60,000 rows). Fraud is made
*partially* separable: modest mean shifts (≈1.3–2.0 standardised units) on a few
PCA features plus a mildly different amount profile, so the classes **overlap
substantially** — a genuine, non-trivial problem rather than a separable toy. The
difficulty was deliberately calibrated after an initial version proved trivially
separable (every model scored PR-AUC ≈ 1.0).

**Splits & leakage control.** Stratified 64/16/20 train/val/test, preserving the
fraud rate in each split. The scaler (RobustScaler on `Time` and `Amount` only —
`V1…V28` are already PCA-centred) is **fit on the training split only** and then
applied to val/test. Operating thresholds are chosen on **validation**, never on
test. All numbers below are on the **held-out test set** (12,000 rows, 36 frauds).

## 4. Method

We implement and compare four models behind one shared interface
(`predict_proba → P(fraud)`):

| Model | Type | Key idea |
|-------|------|----------|
| Logistic Regression | baseline | linear, `class_weight="balanced"` |
| Random Forest | baseline | non-linear tabular ensemble, balanced subsample |
| **MLP** | neural, supervised | `[64,32,16]` + BatchNorm + Dropout(0.3); single logit |
| **Autoencoder** | neural, unsupervised | encoder `[20,14,7]`; trained on legit only |

**MLP.** Feed-forward network emitting one logit, trained with
`BCEWithLogitsLoss` and `pos_weight = n_neg/n_pos ≈ 333` to counter the imbalance
(a focal-loss option is also implemented). Adam (`lr=1e-3`, weight decay `1e-5`),
batch 2048, early stopping on **validation PR-AUC** with best-checkpoint restore.

**Autoencoder.** Trained to reconstruct **only legitimate** transactions; fraud is
flagged by high reconstruction error. The raw MSE is calibrated against the 99th
percentile of normal-training errors into a bounded `[0,1]` anomaly score.

## 5. Experiments & results

Primary metric: **PR-AUC**. Thresholded metrics use the validation-selected
operating point.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | P@100 |
|-------|:------:|:-------:|:---------:|:------:|:--:|:-----:|
| **MLP (ours)** | **0.648** | 0.989 | 0.714 | 0.417 | 0.526 | 0.30 |
| Logistic Regression | 0.624 | 0.989 | 0.739 | 0.472 | 0.576 | 0.27 |
| Random Forest | 0.494 | 0.992 | 0.714 | 0.278 | 0.400 | 0.26 |
| Autoencoder (ours) | 0.075 | 0.916 | 0.112 | 0.472 | 0.181 | 0.11 |

Plots in `reports/figures/`: PR curves (`pr_curves.png`), ROC curves, MLP/AE
learning curves, and the MLP confusion matrix.

**Findings.**

- **The supervised MLP wins on the primary metric** (PR-AUC 0.648), narrowly over
  logistic regression (0.624) and clearly over the random forest (0.494). On
  validation the MLP reached PR-AUC 0.76; the drop on test reflects the tiny
  positive count (36 test frauds), which makes PR-AUC high-variance — an honest
  limitation of rare-event evaluation.
- **ROC-AUC is misleading here.** The random forest has the *highest* ROC-AUC
  (0.992) yet the *lowest* PR-AUC (0.494). Under 0.3% prevalence, ROC-AUC is
  dominated by the easy negatives; PR-AUC is the metric that reflects analyst
  experience. This is the single most important lesson of the project.
- **The autoencoder underperforms** (PR-AUC 0.075). Because our fraud is not an
  extreme outlier but an overlapping shift, reconstruction error separates classes
  only weakly (though still ~25× the base rate). It remains valuable as a
  label-free detector of *novel* patterns, but should not be the sole model.

**Example predictions (MLP).** Caught frauds score ≈0.97–0.999; a *missed* fraud
scored 0.573 (just under the 0.967 threshold) — a genuine boundary case; false
alarms are legitimate transactions scoring ≈0.97. (Full list:
`outputs/examples.json`.)

## 6. Adversarial robustness (red-team)

We attacked the trained MLP's true test frauds with white-box evasion
(`redteam/`). The attacker perturbs features to push the fraud score below the
threshold.

| Attack | ε | Detection rate | Evasion rate |
|--------|:--:|:-------------:|:------------:|
| (clean) | – | 0.417 | – |
| FGSM | 0.05 | 0.361 | 0.639 |
| FGSM | 0.20 | 0.222 | 0.778 |
| FGSM | 1.00 | 0.000 | 1.000 |
| PGD (20 steps) | 0.30 | 0.139 | 0.861 |

**All 36 frauds** became evadable within ε ≤ 2.0, with a median flip of only
ε = 0.05 standardised units. The model is accurate but **not robust** — a strong
argument against deploying a single undefended classifier, and motivation for
future adversarial training. (Report: `outputs/redteam_report.json`.)

## 7. Operational monitoring (blue-team)

`monitoring/` adds what a deployment needs:

- **Drift detection (PSI).** Comparing reference vs. deliberately drifted traffic
  flags the shift correctly: max PSI = 2.00 on `V10` → **ALERT** (threshold 0.25),
  while undrifted traffic stays `stable`.
- **Alerting.** At the MLP operating point, 21 alerts are raised from 12,000
  transactions (0.175% alert rate) with **queue precision 0.714** (15 of 21 are
  real fraud) — a realistic, reviewable analyst workload.

## 8. Limitations

- Headline numbers use **synthetic** data; absolute values differ on the real
  dataset, though the *relative* story (PR-AUC > ROC-AUC as the right metric; MLP ≳
  baselines; AE weak; model not adversarially robust) is expected to hold.
- Only 36 test frauds → high-variance point metrics; k-fold or repeated runs would
  tighten the estimates.
- The model is **not** calibrated for production and makes **no** claim of
  safety-critical readiness.

## 9. Future work

Adversarial training (FGSM/PGD augmentation) to harden the MLP; probability
calibration (Platt/isotonic); cost-sensitive threshold tuning tied to real
fraud/false-alarm costs; sequence models over a cardholder's transaction history;
and evaluation on the real ULB dataset with repeated seeds.

## 10. Use of generative-AI assistance

Per the course academic-integrity policy: the team used an AI coding assistant to
help scaffold boilerplate and documentation. All modelling decisions, the
experimental design, the difficulty calibration, and the analysis in this report
are the team's own, and every result was produced by running the committed code.

## 11. References

1. A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. *Calibrating Probability
   with Undersampling for Unbalanced Classification.* IEEE SSCI, 2015.
2. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. *Focal Loss for Dense
   Object Detection.* ICCV, 2017.
3. I. Goodfellow, J. Shlens, C. Szegedy. *Explaining and Harnessing Adversarial
   Examples.* ICLR, 2015.
4. A. Madry et al. *Towards Deep Learning Models Resistant to Adversarial
   Attacks.* ICLR, 2018.

## 12. Team contributions

See [`../CONTRIBUTORS.md`](../CONTRIBUTORS.md). In short: Xaliq — data pipeline and
neural architectures; Cosqun — metrics, evaluation and monitoring; Ruslan — EDA,
loss functions and adversarial robustness; Elmar — baselines, demo app and CI.
Every member contributed to the neural-network core and can explain their work.

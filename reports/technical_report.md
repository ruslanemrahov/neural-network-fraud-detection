# Neural Network-Based Financial Fraud Detection — Technical Report

**Course:** Neural Networks, Fall 2026 — Azerbaijan State Oil and Industry University
**Team:** Ruslan Amrahov, Cosqun Murselov, Xaliq Qemberli, Elmar Huseyinli
**Topic #14:** Classify suspicious financial transactions under severe class imbalance.
**Dataset:** real ULB credit-card fraud data (284,807 transactions, 492 frauds = 0.17%).

---

## 1. Problem formulation

Card-payment fraud is a rare-event detection problem: in the real data used here,
only **0.17%** of transactions are fraudulent. Two consequences shape every
decision:

1. **Accuracy is meaningless.** A model that labels everything "legitimate"
   already scores ~99.8% accuracy while catching zero fraud. We judge models
   primarily by **PR-AUC (Average Precision)** and by recall at a usable precision.
2. **Errors are asymmetric.** A missed fraud (false negative) is costly; a false
   alarm (false positive) wastes analyst time. The operating threshold is chosen
   deliberately, on validation data, and exposed as a tunable knob.

**Input:** one transaction — `Amount` and 28 anonymised PCA features `V1…V28`.
**Output:** a fraud-risk probability in `[0,1]` plus a binary decision at a chosen
threshold. **Target users:** fraud-operations analysts triaging a queue of flagged
transactions. **Success criteria:** maximise PR-AUC; achieve useful recall while
keeping the alert queue precise enough to act on.

## 2. Related work

The canonical public benchmark is the ULB credit-card fraud dataset (Dal Pozzolo
et al., 2015), where the features are PCA-anonymised. Standard practice combines
cost-sensitive learning or resampling with tree ensembles or neural networks. Our
design draws on **cost-sensitive / focal losses** (Lin et al., 2017), **autoencoder
anomaly detection**, **probability calibration** (Platt; isotonic regression), and
an **adversarial** view of the model (Goodfellow et al., 2015; Madry et al., 2018),
since a real fraudster actively tries to look legitimate.

## 3. Data

**Dataset.** The real **ULB Credit-Card Fraud** dataset — 284,807 transactions by
European cardholders over two days, with **492 frauds (0.1727%)**. Features
`V1…V28` are principal components released by the publishers to protect privacy;
only `Amount` is raw. We download it **anonymously from OpenML** (dataset 1597) with
`python -m data.download_real`, so no Kaggle account is needed. This OpenML copy
omits the original `Time` column, leaving **29 features**; the pipeline handles the
missing column automatically. A synthetic generator reproduces the schema as a
zero-setup fallback (`data/generate_synthetic.py`).

**Splits & leakage control.** Stratified 64/16/20 train/val/test
(182,276 / 45,569 / 56,962 rows), preserving the 0.17% fraud rate in each split.
The scaler (RobustScaler on `Amount`; the PCA features are already centred) is **fit
on the training split only**. Thresholds are chosen on **validation**; all numbers
below are on the untouched **test set** (56,962 rows, 98 frauds).

## 4. Method

Four models behind one shared interface (`predict_proba → P(fraud)`):

| Model | Type | Key idea |
|-------|------|----------|
| Logistic Regression | baseline | linear, `class_weight="balanced"` |
| Random Forest | baseline | tree ensemble, `balanced_subsample` |
| **MLP** | neural, supervised | `[64,32,16]` + BatchNorm + Dropout; single logit |
| **Autoencoder** | neural, unsupervised | encoder `[20,14,7]`; trained on legit only |

**MLP.** Feed-forward network emitting one logit, trained with `BCEWithLogitsLoss`
and `pos_weight = n_neg/n_pos ≈ 580` (a focal-loss option is implemented). Adam
(`lr=1e-3`, weight decay `1e-5`), batch 2048, early stopping on validation PR-AUC
with best-checkpoint restore.

**Autoencoder.** Reconstructs **only legitimate** transactions; fraud is flagged by
high reconstruction error, calibrated against the 99th percentile of normal errors.

**Probability calibration.** Raw outputs rank well but are poor probabilities (the
`pos_weight`-trained MLP pushes scores toward 0/1). We fit an **isotonic calibrator
on the validation split** and apply it to test, which makes the threshold
meaningful and the scores trustworthy. Calibration is monotonic, so it preserves
ranking (PR-AUC/ROC-AUC) while sharply improving the **Brier score**.

## 5. Experiments & results

Primary metric **PR-AUC**; thresholded metrics use the calibrated operating point.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Brier (raw → cal.) |
|-------|:------:|:-------:|:---------:|:------:|:--:|:------------------:|
| **Random Forest** | **0.830** | 0.953 | 0.872 | 0.837 | 0.854 | 0.0004 → 0.0004 |
| **MLP (ours)** | 0.723 | **0.971** | 0.835 | 0.827 | 0.831 | 0.0203 → **0.0006** |
| Logistic Regression | 0.700 | 0.971 | 0.800 | 0.816 | 0.808 | 0.0227 → 0.0006 |
| Autoencoder (ours) | 0.106 | 0.951 | 0.121 | 0.857 | 0.212 | 0.0645 → 0.0015 |

![Precision–Recall curves](figures/pr_curves.png)

**Findings (honest).**

- **The Random Forest wins on PR-AUC (0.830).** On this low-dimensional,
  PCA-featured tabular data a well-tuned tree ensemble is a very strong baseline —
  a common and honestly-reported result. The **MLP is competitive** (PR-AUC 0.723)
  and in fact has the **best ROC-AUC (0.971)**; logistic regression trails slightly.
- **ROC-AUC vs PR-AUC.** The MLP/LogReg have the highest ROC-AUC yet the RF has the
  best PR-AUC — under 0.17% prevalence, ROC-AUC flatters a model, and PR-AUC is the
  metric that reflects the analyst's real experience.
- **Calibration is a clear win.** Isotonic calibration cut the MLP's Brier score
  **~33×** (0.0203 → 0.0006) and logistic regression's ~38×, and moved the MLP's
  operating threshold from ~0.999 to a sensible 0.894. The RF was already
  well-calibrated.
- **The autoencoder underperforms** (PR-AUC 0.106): real fraud overlaps "normal"
  behaviour rather than being an extreme outlier, so reconstruction error separates
  the classes only weakly. It remains useful as a label-free detector of *novel*
  patterns.

![Reliability diagram](figures/reliability.png)

**Best model — confusion matrix (Random Forest, test set):**

![Confusion matrix — Random Forest](figures/confusion_random_forest.png)

**Example predictions (`outputs/examples.json`)** include caught frauds, a *missed*
fraud scoring just under the threshold (a genuine boundary case), and false alarms —
legitimate transactions scoring just above it.

## 6. Adversarial robustness (red-team)

We attacked the MLP's **98 true test frauds** with white-box evasion (`redteam/`),
perturbing features to push the fraud score below the threshold.

| Attack | ε | Detection rate | Evasion rate |
|--------|:--:|:-------------:|:------------:|
| *(clean)* | – | 0.827 | – |
| FGSM | 0.05 | 0.816 | 0.184 |
| FGSM | 0.20 | 0.776 | 0.224 |
| FGSM | 1.00 | 0.541 | 0.459 |
| PGD (20 steps) | 0.30 | 0.745 | 0.255 |

On the real data the model is **partially robust**: **37 of 98** frauds never flip
within ε ≤ 2.0, and the median flip needs ε = 0.50 standardised units — far more
than the trivially-separable synthetic case. Still, a determined attacker evades a
majority of frauds at large ε, motivating adversarial training as future work.

## 7. Operational monitoring (blue-team)

`monitoring/` adds what a deployment needs:

- **Drift detection (PSI).** Undrifted traffic stays `stable` (max PSI 0.0004);
  deliberately drifted traffic triggers **ALERT** (max PSI **2.82** on `V14` ≫ 0.25),
  signalling the need to retrain.
- **Alerting.** At the operating point, 97 alerts are raised from 56,962
  transactions (0.17% alert rate) with **queue precision 0.835** (81 of 97 are real
  fraud) — a short, mostly-correct review queue.

## 8. Limitations

- Even with the full dataset, only 98 test frauds → point metrics (precision,
  recall) are somewhat variable; k-fold / repeated runs would tighten them.
- The strongest model here is a **baseline (RF)**, not the neural net — honest, and
  typical for low-dimensional tabular data. The neural nets' edge is calibrated
  probabilities and extensibility to richer, sequential inputs.
- The MLP is **not** fully adversarially robust, and no model is certified for
  production or safety-critical use.

## 9. Future work

Adversarial training (FGSM/PGD augmentation) to harden the MLP; hyperparameter
search and SMOTE/undersampling comparisons; sequence models over a cardholder's
transaction history; cost-sensitive thresholding tied to real fraud/false-alarm
costs; and deployment behind an API with live drift/alert dashboards.

## 10. Use of generative-AI assistance

Per the course academic-integrity policy: the team used an AI coding assistant to
help scaffold boilerplate and documentation. All modelling decisions, the
experimental design, the calibration and the analysis are the team's own, and every
result above was produced by running the committed code on the real dataset.

## 11. References

1. A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. *Calibrating Probability
   with Undersampling for Unbalanced Classification.* IEEE SSCI, 2015.
2. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. *Focal Loss for Dense
   Object Detection.* ICCV, 2017.
3. I. Goodfellow, J. Shlens, C. Szegedy. *Explaining and Harnessing Adversarial
   Examples.* ICLR, 2015.
4. A. Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.*
   ICLR, 2018.

## 12. Team contributions

See [`../CONTRIBUTORS.md`](../CONTRIBUTORS.md). Xaliq — data pipeline and neural
architectures; Cosqun — metrics, evaluation, calibration and monitoring; Ruslan —
EDA, losses and adversarial robustness; Elmar — baselines, demo app and CI. Every
member contributed to the neural-network core and can explain their work.

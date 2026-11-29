# Innovation Brief — Fraud-Risk Scoring

**One page · Neural Networks Fall 2026 · ASOIU**

## Target user
Fraud-operations / risk analysts at banks and payment processors who review a
queue of flagged transactions. They cannot inspect every transaction, so they need
the **riskiest few surfaced first**, with a tunable precision/recall trade-off.

## Real-world need
Card fraud is rare (<0.3% of transactions) but expensive. Rule-based systems are
brittle and easy to game; teams need a model that (a) ranks risk well under extreme
imbalance, (b) produces a reviewable alert volume, and (c) is honest about how it
can fail. Most student projects stop at "we trained a model"; operational teams
also need **monitoring** and **robustness** evidence before they trust it.

## Proposed benefit
A compact, reproducible system that delivers three things a notebook does not:

1. **Decision-useful ranking** — optimised for PR-AUC, not accuracy, with an
   analyst-facing *queue precision* metric (in our run: 0.71 precision on a 0.18%
   alert rate — i.e. a short, mostly-correct review queue).
2. **Built-in monitoring** — PSI data-drift alerts that fire when live traffic
   drifts from training, signalling when to retrain.
3. **Robustness evidence** — a red-team harness quantifying how easily the model
   is evaded, so the risk is known *before* deployment, not after.

## Why a neural network
The MLP gave the best PR-AUC (0.648 vs 0.624 logistic / 0.494 random forest) and
extends naturally to richer inputs (transaction sequences, embeddings) that linear
and tree baselines handle poorly.

## Next steps toward an MVP
- **Harden:** adversarial training (FGSM/PGD augmentation) against the evasion
  attacks we demonstrated.
- **Calibrate:** turn scores into true probabilities (Platt/isotonic) and set the
  threshold from real fraud-vs-false-alarm costs.
- **Validate:** run on the real ULB dataset + a partner's anonymised feed, with
  repeated seeds and k-fold.
- **Serve:** wrap the scorer behind a small API; the Streamlit app is the demo
  front-end; add drift/alert dashboards for analysts.
- **Pathway:** a strong fit for innovation tracks (e.g. TEKNOFEST / Imagine Cup)
  given the clear user, measurable benefit and responsible-AI framing.

> Academic prototype. Uses anonymised/synthetic data only; not production- or
> safety-critical-ready.

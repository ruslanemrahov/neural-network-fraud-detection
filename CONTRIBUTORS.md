# Team & Individual Contributions

Neural Networks group project (Fall 2026, ASOIU) — Topic #14, fraud detection.

This was a **neural-networks** project, so **every member contributed to the core
ML/NN work**. Each person's outside background (shown in italics) influenced which
part they led, but did not confine them to it — everyone can explain the model,
the metrics and the results.

---

### Xaliq Qemberli — *AI Engineer*
Lead on the neural architectures and data pipeline.
- Leakage-safe preprocessing, stratified splits, torch `Dataset` (`src/data/`).
- MLP and autoencoder architectures (`src/models/mlp.py`, `autoencoder.py`).
- Unified training loop with early stopping and checkpointing (`src/train.py`).
- Synthetic data generator and difficulty calibration (`data/generate_synthetic.py`).

### Cosqun Murselov — *Blue Teamer*
Lead on evaluation, analysis and operational monitoring.
- Imbalance-aware metrics and threshold selection (`src/utils/metrics.py`).
- Full evaluation + baseline comparison + plots (`src/evaluate.py`, `utils/plots.py`).
- PSI data-drift detection and the alerting/queue system (`monitoring/`).
- Established PR-AUC (not accuracy/ROC-AUC) as the project's headline metric.

### Ruslan Amrahov — *Red Teamer*
Lead on data understanding, class-imbalance losses and adversarial robustness.
- Exploratory analysis of imbalance and feature separability (`notebooks/`).
- Weighted-BCE and focal loss for the imbalance (`src/models/losses.py`).
- White-box evasion attacks (FGSM/PGD) and failure-case analysis (`redteam/`).
- Showed the model is accurate but **not robust** — a key report finding.

### Elmar Huseyinli — *Full-stack Developer*
Lead on applied ML, the demo and project infrastructure.
- Classical baselines + the shared model interface (`src/models/baseline.py`).
- Interactive Streamlit fraud-scoring demo (`app/streamlit_app.py`).
- Repository scaffold, packaging, config and CI/CD (`.github/workflows/ci.yml`).
- Reproducibility: anyone can clone, `pip install`, generate data and run everything.

---

### Shared / joint work
Technical report, innovation brief, and the test suite (`tests/`) were written
jointly, with each member testing the module they led. All experimental results in
the report were produced by running the committed code, and the AI-assistance
disclosure is in §10 of the technical report.

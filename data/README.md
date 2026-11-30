# Data

## Primary dataset (recommended)

**Credit Card Fraud Detection** — Machine Learning Group, Université Libre de
Bruxelles (ULB).

- **Access:** Kaggle — `mlg-ulb/creditcardfraud`
  (<https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>)
- **Contents:** 284,807 transactions by European cardholders over two days in
  September 2013; **492 frauds (0.172%)** — a textbook severe-imbalance problem.
- **Schema:** `Time`, `V1…V28`, `Amount`, `Class` (1 = fraud).
- **Privacy / anonymisation:** features `V1…V28` are **principal components**
  produced by the publishers via PCA; the original features and identities are
  not released. Only `Time` and `Amount` are raw.
- **Licence:** released for research under the
  [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
  **We do not redistribute it** — it is git-ignored. Download it yourself.

### How to download

```bash
# Option A (recommended) — anonymous download from OpenML, no account needed
python -m data.download_real

# Option B — Kaggle CLI (needs ~/.kaggle/kaggle.json API token)
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ --unzip

# Option C — download creditcard.csv manually from the Kaggle page into data/
```

Once `data/creditcard.csv` exists, every script uses it automatically.

> **Note:** the OpenML copy (dataset 1597) omits the original `Time` column,
> leaving 29 features (`V1…V28`, `Amount`). The pipeline handles this automatically.

### Citation

> Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi.
> *Calibrating Probability with Undersampling for Unbalanced Classification.*
> IEEE Symposium Series on Computational Intelligence (SSCI), 2015.

## Synthetic fallback (default, non-sensitive)

If `creditcard.csv` is absent, the pipeline uses **synthetic, fully artificial**
data produced by [`generate_synthetic.py`](generate_synthetic.py). It mirrors the
real schema and imbalance so the code, demo and CI run with zero setup and **no
real personal data**.

```bash
python -m data.generate_synthetic
```

| File | Committed? | Purpose |
|------|:----------:|---------|
| `creditcard.csv` | no (git-ignored) | real or full synthetic data for training |
| `sample_transactions.csv` | yes | small sample for a fresh clone, demo & CI |

### Data-use statement

All committed data is synthetic and non-sensitive. The real dataset is already
anonymised by its publishers. This project makes **no claim of safety-critical
deployment readiness** and is for academic use only.

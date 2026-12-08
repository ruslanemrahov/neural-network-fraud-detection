# Real-Time Fraud Detection — Web Demo

A small, soft-looking website that shows the project's **real trained models**
scoring transactions **live**. Nothing is simulated: every probability comes from
`model.predict_proba` on a genuine, leakage-safe transaction drawn from the
**held-out test split** (the same seed-42 split the models were evaluated on, so
these are rows the models never saw during training).

![screenshot of the real-time dashboard](./screenshot.png)

## What it shows

- **Live transaction stream** — real transactions scored one by one, flagged
  `FRAUD` (rose) or `SAFE` (mint), with the key EDA features, the model's fraud
  probability, inference latency, and whether it matches ground truth.
- **Latest decision gauge** — an animated ring with the current fraud risk.
- **Running stats** — processed, flagged, confirmed catches, average inference time.
- **Model switch** — toggle between the **Neural Network (MLP)** and **Random Forest**.
- **Inject fraud** — forces the next row to be a real held-out fraud (handy for a
  live presentation so you can guarantee the audience sees a catch).

## How it works

```
browser (static/)  ──fetch──►  FastAPI (server.py)  ──►  trained models + preprocessor
   soft UI, gauge,                /api/transaction          artifacts/*.joblib, *.pt
   live feed                      /api/meta                  (leakage-safe scaler)
```

- Operating thresholds are each model's **max-F1 point chosen on the non-test
  portion**, so the decision point never peeks at the streamed rows.
- To keep startup instant, `prepare_demo.py` pre-bakes a compact slice of the
  held-out test set (all frauds + a sample of legit) plus the thresholds. The
  server loads that cache; if it is absent it rebuilds the split from the raw
  dataset, and failing that falls back to the synthetic sample.

## Run it

**Easiest — one command each (handles venv, cache, background, URLs):**

```bash
./web/start.sh      # starts in the background, prints the local + LAN URLs
./web/stop.sh       # stops it
# custom port:  PORT=9000 ./web/start.sh
```

`start.sh` keeps running after you close the terminal; it also prints a
`http://<your-LAN-IP>:8000` address you can open from a phone or the projector
laptop on the same Wi-Fi.

**Manual (equivalent):**

```bash
source .venv/bin/activate
python -m src.train        # only if artifacts/ don't exist yet
python -m web.prepare_demo # optional, recommended (fast startup)
python -m web.server       # then open http://localhost:8000
```

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | the web UI |
| `GET` | `/api/meta` | models, thresholds, dataset stats |
| `GET` | `/api/transaction?model=mlp\|rf&force=fraud\|legit` | one real transaction, scored live |

## Notes

- `web/demo_data.csv` / `web/demo_meta.json` are **generated locally** and are
  git-ignored (they are derived from the dataset, which the repo does not
  redistribute). Run `python -m web.prepare_demo` to create them.
- The feed oversamples the (very rare) fraud class slightly so the demo is
  watchable; every single row shown is still a real transaction scored by the
  real model.

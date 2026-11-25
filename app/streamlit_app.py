"""Interactive fraud-risk scoring demo (Streamlit).

Run from the repository root:

    streamlit run app/streamlit_app.py

This app loads the trained models + fitted preprocessor and scores transactions
for fraud risk. It works on **non-sensitive synthetic / sample data** and is an
**academic prototype** — it makes no claim of safety-critical deployment readiness.

If no trained artifacts are present yet, the app explains how to create them
(`python -m src.train --model all`) instead of crashing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Make the `src` package importable when Streamlit runs this file directly.
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.common import load_config, resolve  # noqa: E402

# Expected input schema (same as the dataset).
FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Map a friendly model name -> (artifact filename, loader kind).
MODEL_SPECS = {
    "MLP (neural net)": ("mlp.pt", "mlp"),
    "Autoencoder (anomaly)": ("autoencoder.pt", "autoencoder"),
    "Random Forest": ("random_forest.joblib", "sklearn"),
    "Logistic Regression": ("logistic_regression.joblib", "sklearn"),
    # history key used to read the stored operating threshold
}

# friendly name -> history_<key>.json stem for the stored threshold
HISTORY_KEY = {
    "MLP (neural net)": "mlp",
    "Autoencoder (anomaly)": "autoencoder",
    "Random Forest": None,
    "Logistic Regression": None,
}


# --------------------------------------------------------------------------- #
# Loading helpers (cached so switching tabs does not reload every time)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_config() -> dict:
    return load_config()


@st.cache_resource(show_spinner=False)
def load_preprocessor():
    """Return the fitted Preprocessor, or None if it has not been created yet."""
    from src.data.preprocess import Preprocessor

    cfg = get_config()
    path = resolve(cfg["paths"]["artifacts"]) / "preprocessor.joblib"
    if not path.exists():
        return None
    return Preprocessor.load(path)


def available_models() -> list[str]:
    """Names of models whose artifact file currently exists on disk."""
    cfg = get_config()
    art_dir = resolve(cfg["paths"]["artifacts"])
    return [
        name
        for name, (fname, _) in MODEL_SPECS.items()
        if (art_dir / fname).exists()
    ]


@st.cache_resource(show_spinner=True)
def load_model(name: str):
    """Load a model by its friendly name using the project's loaders."""
    cfg = get_config()
    art_dir = resolve(cfg["paths"]["artifacts"])
    fname, kind = MODEL_SPECS[name]
    path = art_dir / fname

    if kind == "mlp":
        from src.models.mlp import MLP

        return MLP.load(path, hidden_dims=cfg["mlp"]["hidden_dims"],
                        dropout=cfg["mlp"]["dropout"])
    if kind == "autoencoder":
        from src.models.autoencoder import AutoEncoder

        return AutoEncoder.load(path, hidden_dims=cfg["autoencoder"]["hidden_dims"])
    # sklearn baselines
    from src.models.baseline import SklearnModel

    return SklearnModel.load(path)


def stored_threshold(name: str, default: float = 0.5) -> float:
    """Read the operating threshold chosen on validation during training."""
    cfg = get_config()
    key = HISTORY_KEY.get(name)
    if not key:
        return default
    hist = resolve(cfg["paths"]["outputs"]) / f"history_{key}.json"
    if not hist.exists():
        return default
    try:
        with open(hist, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return float(data.get("threshold", default))
    except (ValueError, OSError):
        return default


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def align_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Reorder/complete columns to match what the preprocessor expects."""
    pre = load_preprocessor()
    expected = pre.feature_names_ if pre is not None else FEATURE_COLUMNS

    df = df.copy()
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])

    missing = [c for c in expected if c not in df.columns]
    for c in missing:
        df[c] = 0.0  # fill absent PCA features with the neutral value
    df = df[expected]  # enforce exact order
    return df, missing


def score(model, df: pd.DataFrame) -> np.ndarray:
    """Preprocess a schema-shaped DataFrame and return P(fraud) per row."""
    pre = load_preprocessor()
    X = pre.transform(df)
    return np.asarray(model.predict_proba(X)).ravel()


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Fraud-Risk Scoring Demo",
                       page_icon="🛡️", layout="wide")

    st.title("🛡️ Neural Network Fraud-Risk Scoring")
    st.caption(
        "Academic prototype — Neural Networks course project (ASOIU, Fall 2026). "
        "Scores transactions for fraud risk on **non-sensitive synthetic / sample "
        "data only**. Not for safety-critical or production use."
    )

    models = available_models()
    preprocessor = load_preprocessor()

    if not models or preprocessor is None:
        st.warning(
            "No trained artifacts found yet. Train the models first, then reload "
            "this page:"
        )
        st.code("python -m src.train --model all", language="bash")
        st.stop()

    # --- sidebar controls -------------------------------------------------- #
    st.sidebar.header("Settings")
    model_name = st.sidebar.selectbox("Model", models)
    model = load_model(model_name)

    default_thr = stored_threshold(model_name)
    threshold = st.sidebar.slider(
        "Decision threshold (score ≥ threshold ⇒ FRAUD)",
        min_value=0.0, max_value=1.0, value=float(default_thr), step=0.01,
    )
    st.sidebar.caption(
        f"Default threshold for **{model_name}** (chosen on validation): "
        f"`{default_thr:.3f}`"
    )

    tab_single, tab_batch = st.tabs(["🔍 Single transaction", "📦 Batch scoring (CSV)"])

    # ------------------------------------------------------------------ #
    # Tab 1 — single transaction
    # ------------------------------------------------------------------ #
    with tab_single:
        st.subheader("Score a single transaction")
        col1, col2 = st.columns(2)
        with col1:
            time_val = st.number_input("Time (seconds since first txn)",
                                       value=50000.0, step=1000.0)
        with col2:
            amount_val = st.number_input("Amount", value=100.0, step=10.0,
                                         min_value=0.0)

        st.markdown(
            "The 28 `V` features are anonymised PCA components. Leave them at 0 "
            "(the dataset mean) or expand to experiment."
        )
        v_values: dict[str, float] = {}
        with st.expander("Adjust PCA features V1–V28"):
            grid = st.columns(4)
            for i in range(1, 29):
                col = grid[(i - 1) % 4]
                v_values[f"V{i}"] = col.slider(f"V{i}", -20.0, 20.0, 0.0, 0.1)

        if st.button("Score transaction", type="primary"):
            row = {"Time": time_val, "Amount": amount_val, **v_values}
            df = pd.DataFrame([row])
            df, _ = align_columns(df)
            prob = float(score(model, df)[0])
            is_fraud = prob >= threshold

            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Fraud-risk score", f"{prob:.3f}")
                if is_fraud:
                    st.error("🚨 Decision: **FRAUD** (review required)")
                else:
                    st.success("✅ Decision: **LEGITIMATE**")
            with c2:
                st.progress(min(prob, 1.0))
                st.caption(
                    f"Risk {prob:.1%} vs threshold {threshold:.1%}. "
                    "Scores near the threshold are the ambiguous, hard cases."
                )

    # ------------------------------------------------------------------ #
    # Tab 2 — batch scoring
    # ------------------------------------------------------------------ #
    with tab_batch:
        st.subheader("Score a batch of transactions")
        st.write(
            "Upload a CSV with columns `Time, V1…V28, Amount` (a `Class` column, "
            "if present, is ignored for scoring)."
        )

        uploaded = st.file_uploader("CSV file", type=["csv"])
        use_sample = st.button("…or load the bundled sample data")

        df_in = None
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
        elif use_sample:
            cfg = get_config()
            sample_path = resolve(cfg["data"]["sample_csv"])
            if sample_path.exists():
                df_in = pd.read_csv(sample_path)
            else:
                st.error("Sample file not found. Run `python -m data.generate_synthetic`.")

        if df_in is not None:
            labels = df_in["Class"] if "Class" in df_in.columns else None
            scored_df, missing = align_columns(df_in)
            if missing:
                st.warning(
                    f"{len(missing)} expected column(s) were missing and filled "
                    f"with 0.0: {', '.join(missing[:8])}"
                    + ("…" if len(missing) > 8 else "")
                )

            probs = score(model, scored_df)
            out = df_in.copy()
            out["fraud_risk"] = probs
            out["prediction"] = np.where(probs >= threshold, "FRAUD", "LEGIT")
            out = out.sort_values("fraud_risk", ascending=False)

            n_flagged = int((probs >= threshold).sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions", f"{len(out):,}")
            m2.metric("Flagged as fraud", f"{n_flagged:,}")
            m3.metric("Alert rate", f"{n_flagged / max(len(out), 1):.2%}")

            if labels is not None:
                # Optional: show how many known frauds we caught (sample has labels).
                caught = int(((probs >= threshold) & (labels.values == 1)).sum())
                total_fraud = int((labels.values == 1).sum())
                if total_fraud:
                    st.caption(
                        f"Recall on this file: caught {caught}/{total_fraud} "
                        f"labelled frauds ({caught / total_fraud:.1%})."
                    )

            def _highlight(row):
                color = "background-color: #5a1e1e" if row["prediction"] == "FRAUD" else ""
                return [color] * len(row)

            st.dataframe(
                out.head(500).style.apply(_highlight, axis=1),
                use_container_width=True,
            )
            st.caption("Showing up to 500 highest-risk rows.")

            st.download_button(
                "⬇️ Download scored CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="scored_transactions.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()

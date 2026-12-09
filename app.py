"""
nids_app.py  —  Streamlit interface for the NIDS models
========================================================
Loads the trained models + pipeline saved by train_nids_models.py from
./nids_model/ and classifies NEW network-traffic flows.

Run:
    streamlit run nids_app.py

Every new input is classified by ALL trained models; the best-performing
model is highlighted.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR   = "nids_model"
TARGET      = "Label"

# ---------------------------------------------------------------------------
# Load artifacts (cached so we only read disk once per session)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading trained models...")
def load_artifacts():
    if not os.path.isdir(MODEL_DIR):
        return None
    models        = joblib.load(os.path.join(MODEL_DIR, "models.pkl"))
    preprocessor  = joblib.load(os.path.join(MODEL_DIR, "preprocessor.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        metadata = json.load(f)
    return models, preprocessor, feature_names, metadata


@st.cache_data
def load_reference_rows(n=3):
    """Load a few real dataset rows to use as 'sample input' examples."""
    df = pd.read_csv("NIDS_DATASET.csv", nrows=n, low_memory=False)
    return df


def prepare_input(df, feature_names, preprocessor):
    """Coerce a user DataFrame into the exact feature matrix the model expects.

    - keeps only known feature columns (drops Label / source_file / extras)
    - fills any missing value with the imputer's learned median
    - aligns column order to the training order
    """
    if "Label" in df.columns:
        df = df.drop(columns=["Label"])
    if "source_file" in df.columns:
        df = df.drop(columns=["source_file"])

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    # Reindex to the exact training feature set (missing -> NaN, then imputed)
    df = df.reindex(columns=feature_names)

    X = preprocessor.transform(df.astype(np.float32))
    return X, df


def classify_all(X):
    """Run every trained model on X.

    Returns a DataFrame (one row per flow, one column per model) of
    0/1 predictions, plus a dict {model: probabilities} for attack class.
    """
    pred_table = {}
    prob_table = {}
    for name, m in models.items():
        p = m.predict(X)
        proba = m.predict_proba(X)
        proba = proba[:, 1] if proba.shape[1] == 2 else proba
        pred_table[name] = p
        prob_table[name] = proba
    preds = pd.DataFrame(pred_table)
    probs = pd.DataFrame(prob_table)
    return preds, probs


def single_flow_report(preds_row, probs_row, best):
    """Build the per-model results table for one flow."""
    rows = []
    for name in models:
        p = preds_row[name]
        prob = probs_row[name]
        rows.append({
            "Model": name + ("  ⭐ best" if name == best else ""),
            "Verdict": ("🔴 Attack" if p == 1 else "🟢 Benign"),
            "Attack probability": f"{prob * 100:.1f}%",
        })
    df = pd.DataFrame(rows)
    df = df.sort_values("Attack probability", key=lambda s: s.str.rstrip("%").astype(float),
                        ascending=False)
    return df


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="NIDS Intrusion Detection", page_icon="🛡️")
st.title("🛡️ Network Intrusion Detection")
st.caption("Classify new network-traffic flows as **Benign** or **Attack** using "
           "LazyPredict-trained models. Every input is scored by all models; "
           "the best-performing one is highlighted.")

loaded = load_artifacts()
if loaded is None:
    st.error(
        f"Model folder `{MODEL_DIR}/` not found. "
        "Train the models first, then re-run this app."
    )
    st.code("python train_nids_models.py")
    st.stop()

models, preprocessor, feature_names, metadata = loaded
n_features = len(feature_names)
best = metadata.get("best_model")
if best not in models:
    best = None

# ---- Header ----
st.subheader("Model summary")
c1, c2 = st.columns(2)
c1.metric("Features", n_features)
c2.metric("Models available", len(models))

if best:
    st.info(f"**Best-performing model: {best}** — highlighted in the results below.")
else:
    st.caption("All models are shown; no single model was flagged as best in metadata.")

# ===========================================================================
# INPUT MODES
# ===========================================================================
tab1, tab2, tab3 = st.tabs(["📋 Single flow", "📄 CSV batch", "⚙️ Key features"])

# ---- MODE 1: single flow (paste values) ----
with tab1:
    st.markdown(
        "Paste the **raw feature values** for one flow (comma-separated, "
        f"matching the {n_features} features in dataset order). "
        "Missing/blank values are filled with the training median."
    )
    with st.expander("Show the expected feature order"):
        st.table(
            pd.DataFrame(
                {"#": list(range(1, n_features + 1)), "feature": feature_names}
            )
        )

    raw = st.text_area(
        "Feature values (one line per flow)",
        placeholder="e.g. 6,23936,3,4,316,935,316,0,105.33,182.44,...",
        height=100,
    )
    if st.button("Show a real dataset row as an example"):
        try:
            ref = load_reference_rows(3)
            row_vals = [ref.loc[0, c] for c in feature_names if c in ref.columns]
            st.code(", ".join(str(v) for v in row_vals), language=None)
            st.caption("Copy the values above into the box.")
        except Exception as e:
            st.warning(f"Couldn't load an example row: {e}")

    if st.button("Classify", type="primary", key="classify_single"):
        vals = [v.strip() for v in raw.replace("\n", ",").split(",")]
        if not any(v for v in vals):
            st.warning("Enter at least one value.")
        else:
            # pad / truncate to exactly n_features (blanks become NaN -> median)
            if len(vals) < n_features:
                vals = vals + [""] * (n_features - len(vals))
            vals = vals[:n_features]
            row = pd.DataFrame([vals], columns=feature_names)
            X, _ = prepare_input(row, feature_names, preprocessor)
            preds, probs = classify_all(X)
            report = single_flow_report(preds.iloc[0], probs.iloc[0], best)
            st.markdown("### Results (all models)")
            st.dataframe(report, use_container_width=True, hide_index=True)
            # consensus
            n_atk = int((preds.iloc[0] == 1).sum())
            verdict = "🔴 Attack" if n_atk > len(models) / 2 else "🟢 Benign"
            st.markdown(f"**Consensus ({n_atk}/{len(models)} models): {verdict}**")

# ---- MODE 2: CSV batch ----
with tab2:
    st.markdown(
        "Upload a CSV of new flows. Every flow is classified by **all** models. "
        "A `Label` column is ignored (kept for reference)."
    )
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up:
        updf = pd.read_csv(up, low_memory=False)

        X, _ = prepare_input(updf, feature_names, preprocessor)
        preds, probs = classify_all(X)

        result = updf.copy()
        for name in models:
            result[name] = np.where(preds[name].to_numpy() == 1, "Attack", "Benign")
        # consensus: attack if more than half the models flag it
        n_flag = preds.sum(axis=1).to_numpy()
        result["consensus"] = np.where(n_flag > len(models) / 2, "Attack", "Benign")

        n = len(preds)
        n_atk = int((n_flag > len(models) / 2).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{n:,}")
        c2.metric("Flagged Attack (consensus)", f"{n_atk:,}")
        c3.metric("Attack rate", f"{n_atk / max(n, 1) * 100:.1f}%")

        st.markdown("Per-model predictions (last 50 rows):")
        st.dataframe(result.tail(50), use_container_width=True, height=300)
        st.download_button(
            "Download predictions (CSV)",
            result.to_csv(index=False).encode("utf-8"),
            file_name="nids_predictions.csv",
            mime="text/csv",
        )

# ---- MODE 3: key-feature guided form ----
with tab3:
    st.markdown(
        "Only a handful of flow features drive most detections. Fill in the "
        "ones you know — the rest are filled with their training medians."
    )
    top = metadata.get("top_features", feature_names[:12])
    # learned medians (imputer statistics)
    medians = preprocessor.named_steps["imputer"].statistics_
    med_series = pd.Series(medians, index=feature_names)

    entered = {}
    cols = st.columns(2)
    for i, feat in enumerate(top):
        with cols[i % 2]:
            entered[feat] = st.number_input(
                feat,
                value=float("nan"),
                format="%.4g",
                key=f"kf_{feat}",
            )

    if st.button("Classify with key features", type="primary", key="classify_kf"):
        base = pd.DataFrame(
            {f: [float(med_series[f])] for f in feature_names}
        )
        for feat, v in entered.items():
            if feat in base.columns and not (isinstance(v, float) and np.isnan(v)):
                base[feat] = v
        X, _ = prepare_input(base, feature_names, preprocessor)
        preds, probs = classify_all(X)
        report = single_flow_report(preds.iloc[0], probs.iloc[0], best)
        st.markdown("### Results (all models)")
        st.dataframe(report, use_container_width=True, hide_index=True)
        n_atk = int((preds.iloc[0] == 1).sum())
        verdict = "🔴 Attack" if n_atk > len(models) / 2 else "🟢 Benign"
        st.markdown(f"**Consensus ({n_atk}/{len(models)} models): {verdict}**")

"""
NIDS Streamlit App — COMMUNITY CLOUD EDITION
=============================================
Same interface as nids_app.py, but deployment-friendly:
  - does NOT require NIDS_DATASET.csv (example-row feature is optional)
  - no lazypredict dependency at runtime
  - reads models from ./nids_model/ (committed to the repo)

Run locally:      streamlit run deploy_app.py
Deploy:           this exact file becomes "app.py" in your GitHub repo.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = "nids_model"
N_TOP_FEATURES = 12
DATASET_PATH = "NIDS_DATASET.csv"  # optional, only used for example-row helper


# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading trained models...")
def load_artifacts():
    paths = {
        "model": os.path.join(MODEL_DIR, "models.pkl"),
        "preprocessor": os.path.join(MODEL_DIR, "preprocessor.pkl"),
        "feature_names": os.path.join(MODEL_DIR, "feature_names.pkl"),
        "meta": os.path.join(MODEL_DIR, "metadata.json"),
    }
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    models = joblib.load(paths["model"])
    preprocessor = joblib.load(paths["preprocessor"])
    feature_names = joblib.load(paths["feature_names"])
    with open(paths["meta"]) as f:
        meta = json.load(f)
    return models, preprocessor, feature_names, meta


@st.cache_data
def load_reference_rows(n=3):
    df = pd.read_csv(DATASET_PATH, nrows=n, low_memory=False)
    return df


def feature_medians(preprocessor, feature_names):
    stats = preprocessor.named_steps["imputer"].statistics_
    return np.asarray(stats, dtype=np.float32)


def prepare_input(df, feature_names, preprocessor):
    for c in ("Label", "source_file"):
        if c in df.columns:
            df = df.drop(columns=[c])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.reindex(columns=feature_names)
    X = preprocessor.transform(df.astype(np.float32))
    return X


def top_features(model, feature_names, metadata):
    fi = metadata.get("feature_importance", {})
    if fi:
        return pd.Series(fi, index=feature_names).sort_values(ascending=False)
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    return pd.Series(np.ones(len(feature_names)) / len(feature_names), index=feature_names)


# ---------------------------------------------------------------------------
st.set_page_config(page_title="NIDS Intrusion Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Network Intrusion Detection")
st.caption("Classify network-traffic flows as **Benign** or **Attack** "
           "(CIC-IDS2018, LazyPredict-trained models).")

loaded = load_artifacts()
if loaded is None:
    st.error(f"Model folder `{MODEL_DIR}/` not found next to this app.")
    st.stop()

models, preprocessor, feature_names, metadata = loaded
n_features = len(feature_names)
accs = metadata.get("accuracies", {})
best = metadata.get("best_model")
if best not in accs and accs:
    best = max(accs, key=accs.get)

c1, c2, c3 = st.columns(3)
c1.metric("Best model", best or "—")
c2.metric("Test accuracy", f"{(accs.get(best, 0)) * 100:.1f}%")
c3.metric("Features", n_features)

with st.expander("All model accuracies"):
    ranked = sorted(accs.items(), key=lambda x: x[1], reverse=True)
    st.table(pd.DataFrame(
        [{"Model": k, "Test accuracy (%)": round(v * 100, 2)} for k, v in ranked]
    ))

st.divider()
model_choice = st.selectbox(
    "Choose a model",
    options=list(models.keys()),
    format_func=lambda m: f"{m} ({accs.get(m, 0) * 100:.1f}%)" if m in accs else m,
    index=list(models.keys()).index(best) if best in models else 0,
)
model = models[model_choice]

tab1, tab2, tab3 = st.tabs(["📋 Single flow", "📄 CSV batch", "⚙️ Key features"])

# ---------------- single flow ----------------
with tab1:
    st.markdown(f"Paste the **{n_features} feature values** for one flow "
                "(comma-separated, dataset column order). Blanks are median-filled.")
    if st.button("Show feature order"):
        st.table(pd.DataFrame({"#": range(1, n_features + 1), "feature": feature_names}))

    if os.path.exists(DATASET_PATH):
        if st.button("Show a real dataset row as example"):
            ref = load_reference_rows(3)
            feats = [c for c in feature_names if c in ref.columns]
            st.code(", ".join(str(v) for v in ref.loc[0, feats].values), language=None)
            st.caption("Copy these values into the box below.")

    raw = st.text_area("Feature values (one flow)", height=120,
                       placeholder="6,23936,3,4,316,935,...")
    if st.button("Classify", type="primary", key="c1"):
        vals = [v.strip() for v in raw.replace("\n", ",").split(",")]
        if not any(vals):
            st.warning("Enter at least one value.")
        else:
            if len(vals) < n_features:
                vals = vals + [""] * (n_features - len(vals))
            row = pd.DataFrame([vals[:n_features]], columns=feature_names)
            X = preprocessor.transform(row.astype(np.float32).values)
            pred = model.predict(X)
            prob = model.predict_proba(X)[0]
            verdict = "🔴 ATTACK" if pred[0] == 1 else "🟢 BENIGN"
            st.markdown(f"### Result: {verdict}  (*{model_choice}*)")
            st.progress(float(prob[1]), text=f"Attack probability: {prob[1]*100:.1f}%")

# ---------------- CSV batch ----------------
with tab2:
    st.markdown("Upload a CSV of new flows. `Label` / `source_file` columns are "
                "ignored; if `Label` is present, accuracy against it is reported.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up and st.button("Classify file", key="c2"):
        updf = pd.read_csv(up, low_memory=False)
        true_labels = updf["Label"] if "Label" in updf.columns else None
        X = prepare_input(updf, feature_names, preprocessor)
        pred = model.predict(X)
        proba = model.predict_proba(X)[:, 1]
        result = updf.copy()
        result["predicted"] = np.where(pred == 1, "Attack", "Benign")
        result["attack_probability"] = np.round(proba, 4)

        n = len(pred)
        n_atk = int((pred == 1).sum())
        cA, cB, cC = st.columns(3)
        cA.metric("Rows", f"{n:,}")
        cB.metric("Flagged Attack", f"{n_atk:,}")
        cC.metric("Attack rate", f"{n_atk / max(n, 1) * 100:.1f}%")
        st.dataframe(result.tail(100), use_container_width=True, height=300)
        st.download_button("Download predictions", result.to_csv(index=False).encode(),
                           "nids_predictions.csv", "text/csv")
        if true_labels is not None:
            y_true = (true_labels.astype(str).str.strip().str.casefold() != "benign").astype(int).to_numpy()
            ok = int((y_true == pred).sum())
            st.info(f"Against provided labels: accuracy {ok / max(n, 1) * 100:.1f}% "
                    f"({ok:,}/{n:,} correct)")

# ---------------- key features ----------------
with tab3:
    st.markdown("Enter a value for each of the most important features "
                "(blank = training median). All other features are median-filled.")
    fi = top_features(model, feature_names, metadata)
    top = metadata.get("top_features", fi.head(N_TOP_FEATURES).index.tolist())
    medians = feature_medians(preprocessor, feature_names)
    name_to_idx = {n_: i for i, n_ in enumerate(feature_names)}

    entered = {}
    cols = st.columns(2)
    for i, fname in enumerate(top):
        with cols[i % 2]:
            entered[fname] = st.text_input(fname, value="", key=f"kf_{fname}",
                                           placeholder="blank = median")
            st.caption(f"importance = {fi.get(fname, 0):.4f}")

    if st.button("Classify", type="primary", key="c3"):
        row = medians.copy()
        for fname, val in entered.items():
            val = (val or "").strip()
            if val == "":
                continue
            try:
                row[name_to_idx[fname]] = float(val)
            except (ValueError, KeyError):
                st.warning(f"Invalid value '{val}' for {fname}; kept median.")
        X = preprocessor.transform(row.reshape(1, -1))
        pred = model.predict(X)
        prob = model.predict_proba(X)[0]
        verdict = "🔴 ATTACK" if pred[0] == 1 else "🟢 BENIGN"
        st.markdown(f"### Result: {verdict}  (*{model_choice}*)")
        st.progress(float(prob[1]), text=f"Attack probability: {prob[1]*100:.1f}%")

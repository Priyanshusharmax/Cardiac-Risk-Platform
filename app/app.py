import json, joblib
import pandas as pd
import streamlit as st
import shap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Cardiac Risk Platform", page_icon="🫀")


@st.cache_resource
def load():
    m = ROOT / "models"
    cad = joblib.load(m / "cad_model_calibrated.joblib")
    cad_meta = json.load(open(m / "cad_meta_calibrated.json"))
    hf = joblib.load(m / "hf_model.joblib")
    hf_meta = json.load(open(m / "hf_meta.json"))
    return cad, cad_meta, hf, hf_meta          # exactly 4 values


@st.cache_resource
def load_explainer():
    cad, meta, _, _ = load()
    bg = pd.read_csv(ROOT / "models" / "cad_background.csv")[meta["features"]]
    f = lambda d: cad.predict_proba(pd.DataFrame(d, columns=meta["features"]))[:, 1]
    return shap.Explainer(f, bg, algorithm="permutation")


cad, cad_meta, hf, hf_meta = load()


def yn(label):
    return 1 if st.radio(label, ["No", "Yes"], horizontal=True) == "Yes" else 0


st.title("🫀 Cardiac Risk Platform")
st.warning("Educational screening demo. NOT a diagnostic tool and not medical advice. "
           "Models were trained on a 2015 US survey and a single-hospital cohort, with no clinical validation.")

tab1, tab2, tab3 = st.tabs(["CAD risk screening", "Heart failure prognosis", "About / results"])

# ---------------- Module 1: CAD ----------------
AGE = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
       "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]

with tab1:
    st.subheader("Module 1: coronary heart disease risk screening")
    st.caption("Estimates how likely a person with these answers is to report heart disease or a heart attack "
               "(BRFSS 2015 survey, about 230k respondents).")
    with st.form("cad_form"):
        v = {}
        c1, c2 = st.columns(2)
        with c1:
            v["Age"] = AGE.index(st.selectbox("Age group", AGE, index=6)) + 1
            v["Sex"] = ["Female", "Male"].index(st.selectbox("Sex", ["Female", "Male"], key="cad_sex"))
            v["BMI"] = st.number_input("BMI", min_value=12.0, max_value=60.0, value=27.0, step=0.1)
            v["Diabetes"] = ["No", "Prediabetes / borderline", "Yes"].index(
                st.selectbox("Diabetes", ["No", "Prediabetes / borderline", "Yes"]))
            v["HighBP"] = yn("Told you have high blood pressure?")
            v["HighChol"] = yn("Told you have high cholesterol?")
            v["CholCheck"] = yn("Cholesterol checked in the last 5 years?")
            v["Smoker"] = yn("Smoked at least 100 cigarettes in your life?")
        with c2:
            v["PhysActivity"] = yn("Any physical activity in the past 30 days?")
            v["Fruits"] = yn("Eat fruit daily?")
            v["Veggies"] = yn("Eat vegetables daily?")
            v["HvyAlcoholConsump"] = yn("Heavy drinker? (men >14, women >7 drinks/week)")
            v["AnyHealthcare"] = yn("Have any health coverage?")
            v["NoDocbcCost"] = yn("Skipped a doctor visit because of cost (past year)?")
            v["MentHlth"] = st.slider("Days of poor mental health (past 30)", 0, 30, 0)
        go = st.form_submit_button("Estimate")

    if go:
        row = pd.DataFrame([v])[cad_meta["features"]]
        p = float(cad.predict_proba(row)[0, 1])
        T = cad_meta["threshold"]
        band = "Low" if p < 0.05 else ("Moderate" if p < T else "Elevated")
        st.metric("Estimated likelihood (survey-based)", f"{p * 100:.1f}%")
        st.write(f"**Band: {band}** (screening threshold {T * 100:.1f}%, about the survey's average rate)")
        if p >= T:
            st.error("Above the screening threshold. Worth discussing with a doctor.")
        else:
            st.success("Below the screening threshold. This does not rule out heart disease.")
        st.caption("Share of similar respondents who reported heart disease in the 2015 survey. "
                   "Not a 10-year risk and not a diagnosis. The band cut-offs (5% and the threshold) are design choices.")

        with st.spinner("Explaining..."):
            ex = load_explainer()(row, max_evals=2 * len(row.columns) + 1 + 100)
        contrib = pd.Series(ex.values[0], index=row.columns)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)
        st.write("**What moved this estimate most (vs. an average respondent):**")
        for name, val in top.items():
            arrow = "▲ raises" if val > 0 else "▼ lowers"
            st.write(f"- {name} = {row[name].iloc[0]:g}: {arrow} the estimate by {abs(val) * 100:.1f} points")
        st.caption("Explains the model's behaviour (association), not causes.")

# ---------------- Module 2: Heart failure ----------------
with tab2:
    st.subheader("Module 2: heart failure mortality risk")
    st.caption("For patients ALREADY diagnosed with heart failure. Prognosis, not screening. "
               "Trained on 299 patients from one hospital.")
    feats = hf_meta["features"]
    with st.form("hf_form"):
        specs = {
            "age": lambda: st.number_input("Age (years)", 40, 95, 60),
            "anaemia": lambda: yn("Anaemia?"),
            "creatinine_phosphokinase": lambda: st.number_input("CPK (mcg/L)", 20, 8000, 250),
            "diabetes": lambda: yn("Diabetes?"),
            "ejection_fraction": lambda: st.number_input("Ejection fraction (%)", 10, 80, 38),
            "high_blood_pressure": lambda: yn("High blood pressure?"),
            "platelets": lambda: st.number_input("Platelets (per mL)", 25000.0, 850000.0, 262000.0, step=1000.0),
            "serum_creatinine": lambda: st.number_input("Serum creatinine (mg/dL)", 0.5, 10.0, 1.1, step=0.1),
            "serum_sodium": lambda: st.number_input("Serum sodium (mEq/L)", 110, 150, 137),
            "sex": lambda: ["Female", "Male"].index(st.selectbox("Sex", ["Female", "Male"], key="hf_sex")),
            "smoking": lambda: yn("Smoker?"),
        }
        hv = {f: specs[f]() for f in feats}
        go2 = st.form_submit_button("Estimate")
    st.caption("This model uses only: " + ", ".join(feats))

    if go2:
        s = float(hf.predict_proba(pd.DataFrame([hv])[feats])[0, 1])
        T2 = hf_meta["threshold"]
        st.metric("Model risk score", f"{s:.2f}")
        if s >= T2:
            st.error("Higher-risk group (above the threshold that caught about 80% of deaths in cross-validation).")
        else:
            st.success("Lower-risk group.")
        st.caption("The score ranks patients; it is NOT a calibrated probability. 299 patients is a small sample.")

# ---------------- About ----------------
with tab3:
    st.subheader("Method and results")
    st.markdown("""
**Module 1 (CAD screening):** BRFSS 2015, 229,781 respondents after removing 23,899 duplicate rows; 10.3% positive.
Gradient boosting with class weights, then isotonic calibration. 15 features: risk factors and lifestyle only.
GenHlth, DiffWalk, PhysHlth and Stroke were excluded because they mostly detect existing illness. Income and Education were
excluded on purpose (fairness; cost about 0.007 PR-AUC in cross-validation).
Held-out test, evaluated once: ROC-AUC 0.81, PR-AUC 0.30 (random = 0.10), recall 0.80 at precision 0.22 (10.4% threshold), Brier 0.081.

**Module 2 (HF prognosis):** 299 patients, 32% died. `time` excluded as leakage.
Repeated 5-fold CV (x10) over 6 configurations; best was a random forest on ejection fraction and serum creatinine only.
Out-of-fold ROC-AUC 0.81 (95% CI 0.76-0.86), PR-AUC 0.67 (CI 0.58-0.76; random = 0.32).
The other nine features did not improve CV scores. The winner is slightly optimistic (best of 6 on the same folds).

**Limitations:** self-reported survey data, no ECG or lab values in Module 1, one hospital in Module 2,
no external validation, association not causation, not a medical device.
""")
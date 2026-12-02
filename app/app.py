import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import joblib
import pandas as pd
import numpy as np
import shap
import streamlit as st
import matplotlib.pyplot as plt
from diabetes.pipeline import FEATURES

st.set_page_config(page_title="Diabetes XAI",layout="centered")
st.title("Explainable diabetes classification")
st.warning("Educational ML demonstration only. Not a diagnostic tool or clinically validated risk estimate.")

@st.cache_resource
def load_bundle():
    # Only load locally generated, trusted artifacts.
    return joblib.load(ROOT/"artifacts/pipeline.joblib")

if not (ROOT/"artifacts/pipeline.joblib").exists():
    st.info("Run python -m diabetes.train from the repository root first.")
    st.stop()
bundle=load_bundle()
model=bundle["model"]
defaults=[1,120,70,20,80,30,.4,35]
with st.form("features"):
    values=[st.number_input(f,min_value=0.0,value=float(v)) for f,v in zip(FEATURES,defaults)]
    submitted=st.form_submit_button("Explain prediction")
if submitted:
    if not np.isfinite(values).all() or values[0]%1 or values[-1]%1 or values[-1]<=0:
        st.error("Enter finite values, whole-number pregnancies and a positive whole-number age.")
        st.stop()
    row=pd.DataFrame([values],columns=FEATURES)
    p=float(model.predict_proba(row)[0,1])
    st.metric("Model positive-class probability",f"{p:.1%}")
    st.write("Model class:",int(p>=bundle["threshold"]))
    st.caption("Internal validation only; probability is not a clinical risk estimate.")
    def predict(x):
        return model.predict_proba(pd.DataFrame(x,columns=FEATURES))[:,1]
    with st.spinner("Computing feature contributions"):
        explainer=shap.Explainer(predict,bundle["background"],algorithm="exact")
        explanation=explainer(row)
        shap.plots.waterfall(explanation[0],show=False)
        fig=plt.gcf()
        st.pyplot(fig)
        plt.close(fig)
    st.caption("SHAP describes contributions to this model's probability relative to its training background, not causal medical effects.")

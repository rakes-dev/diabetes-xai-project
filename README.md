# Diabetes XAI | Reproducible explainable classification

Educational Python ML project using the repository's Pima diabetes dataset, scikit-learn, SHAP and Streamlit. **Not a diagnostic tool or clinically validated risk estimator.**

## Methodology

- Stratified 80/20 holdout; seed 42 by default.
- Five-fold stratified training-only comparison of logistic regression, random forest and gradient boosting using ROC-AUC, average precision and F1.
- Invalid zero values in five medical features become missing values; median imputation and scaling are fitted inside each fold.
- Select by mean CV ROC-AUC; sigmoid calibration using training-only folds. Choose a decision threshold by F1 on outer-fold predictions of the selected calibrated model.
- Evaluate the final calibrated pipeline on the holdout, including ROC-AUC, average precision, accuracy, F1, precision, sensitivity, specificity, Brier score, log loss and confusion matrix.
- SHAP explains the actual calibrated probability function using a small training-only background.

Model selection precedes threshold cross-validation, so threshold-selection scores are not an independent estimate of the full selection procedure. The holdout is internal, not external validation. The historical notebook used the same dataset; this is not a prospectively unseen clinical cohort.

## Quick start

Python 3.11 recommended.

```bash
git clone https://github.com/rakes-dev/diabetes-xai-project.git
cd diabetes-xai-project
python -m venv .venv
# Activate the environment for your operating system.
pip install -r requirements.txt
python -m diabetes.train
python -m pytest -q
streamlit run app/app.py
```

Training creates artifacts/pipeline.joblib and artifacts/metrics.json. Load only trusted locally generated joblib files. The report records dataset SHA-256, seed, package versions, fold scores, selected model, threshold and holdout metrics.

## Results

No new numerical benchmark is asserted here until training is executed. Consult the generated metrics.json or the CI evaluation-report artifact. The original notebook and pickle files are retained for historical reference only; they are not used by the revised application. Its earlier evaluation included preprocessing leakage and should not be used as a validated benchmark.

## Docker

```bash
docker build -t diabetes-xai .
docker run --rm -p 127.0.0.1:8501:8501 diabetes-xai
```

## Structure

- diabetes/pipeline.py — shared preprocessing and candidate models
- diabetes/train.py — reproducible training and evaluation CLI
- app/app.py — Streamlit inference and SHAP
- tests/ — regression and training integration tests
- data/ — existing dataset
- notebooks/ — historical exploration
- .github/workflows/ci.yml — tests, evaluation report and container build

## Limitations

Small historical dataset; population representativeness, dataset provenance and redistribution rights require verification. No external validation or clinical deployment is claimed. SHAP explains model behavior, not causation. Direct dependencies are pinned; transitive dependencies and platform-level numerical variation remain. Do not enter identifiable patient data.

Author: Rakesh Sardar | https://github.com/rakes-dev

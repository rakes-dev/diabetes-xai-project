import argparse
import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    f1_score, precision_score, recall_score, confusion_matrix, brier_score_loss, log_loss)
from diabetes.pipeline import FEATURES, SEED, models, make_pipeline

ROOT = Path(__file__).resolve().parents[1]

def metrics(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y,p), average_precision=average_precision_score(y,p),
        accuracy=accuracy_score(y,pred), f1=f1_score(y,pred,zero_division=0),
        precision=precision_score(y,pred,zero_division=0), sensitivity=recall_score(y,pred),
        specificity=float(tn/(tn+fp)), brier=brier_score_loss(y,p), log_loss=log_loss(y,p),
        confusion_matrix=[[int(tn),int(fp)],[int(fn),int(tp)]])

def train(data, output, seed=SEED):
    data, output = Path(data), Path(output)
    df = pd.read_csv(data)
    X, y = df[FEATURES], df["Outcome"]
    if set(y.unique()) != {0,1} or not np.isfinite(X.to_numpy()).all():
        raise ValueError("Expected finite numeric features and binary labels")
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.2,stratify=y,random_state=seed)
    cv = StratifiedKFold(5,shuffle=True,random_state=seed)
    candidates = models(seed)
    comparison = {}
    for name, estimator in candidates.items():
        scores = cross_validate(make_pipeline(estimator), Xtr,ytr,cv=cv,
            scoring=["roc_auc","average_precision","f1"],error_score="raise")
        comparison[name] = {k: {"mean":float(np.mean(v)), "std":float(np.std(v)),
            "folds":v.tolist()} for k,v in scores.items() if k.startswith("test_")}
    winner = max(comparison,key=lambda k: comparison[k]["test_roc_auc"]["mean"])
    base = make_pipeline(candidates[winner])
    calibrated = CalibratedClassifierCV(base,method="sigmoid",
        cv=StratifiedKFold(5,shuffle=True,random_state=seed),ensemble=False)
    # Outer folds keep each threshold-selection prediction out of its own fit.
    oof = cross_val_predict(calibrated,Xtr,ytr,cv=cv,method="predict_proba")[:,1]
    threshold = float(max(np.linspace(.1,.9,81),key=lambda t:f1_score(ytr,oof>=t)))
    calibrated.fit(Xtr,ytr)
    p = calibrated.predict_proba(Xte)[:,1]
    report = {"seed":seed,"dataset_sha256":hashlib.sha256(data.read_bytes()).hexdigest(),
        "train_rows":len(Xtr),"test_rows":len(Xte),"selected_model":winner,
        "cv":comparison,"threshold":threshold,"holdout":metrics(yte,p,threshold),
        "holdout_at_0_5":metrics(yte,p,.5),"python":platform.python_version(),
        "versions":{k:version(k) for k in ["numpy","pandas","scikit-learn","joblib","shap"]},
        "limitations":"Internal holdout only; historical dataset; not clinical validation."}
    output.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":calibrated,"threshold":threshold,"background":Xtr.sample(min(32,len(Xtr)),random_state=seed)},output/"pipeline.joblib")
    (output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"data/diabetes.csv")
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    print(json.dumps(train(args.data,args.output,args.seed),indent=2))

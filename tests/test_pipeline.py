from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from diabetes.pipeline import FEATURES, make_pipeline, models
from diabetes.train import train, metrics

def test_imputation_is_training_only():
    X=pd.DataFrame([[0,100,70,20,80,25,.3,30],[1,200,80,30,100,35,.5,40],
                    [2,0,0,0,0,0,.6,50],[3,150,75,25,90,30,.4,35]],columns=FEATURES)
    pipe=make_pipeline(models()["logistic"]).fit(X,[0,1,0,1])
    pre=pipe.named_steps["preprocess"]
    before=pre.named_transformers_["medical"].named_steps["impute"].statistics_.copy()
    probe=X.iloc[[2]].copy()
    assert np.isfinite(pipe.predict_proba(probe)).all()
    assert before[0]==150
    np.testing.assert_array_equal(before,pre.named_transformers_["medical"].named_steps["impute"].statistics_)

def test_metrics():
    result=metrics([0,0,1,1],np.array([.1,.8,.2,.9]),.5)
    assert result["confusion_matrix"]==[[1,1],[1,1]]
    assert result["sensitivity"]==.5

def test_training_and_reload(tmp_path):
    data=Path(__file__).resolve().parents[1]/"data/diabetes.csv"
    report=train(data,tmp_path)
    assert report["train_rows"]+report["test_rows"]==len(pd.read_csv(data))
    assert len(report["cv"])==3
    bundle=joblib.load(tmp_path/"pipeline.joblib")
    p=bundle["model"].predict_proba(pd.read_csv(data)[FEATURES].head())
    assert p.shape==(5,2)
    np.testing.assert_allclose(p.sum(axis=1),1)
    assert (tmp_path/"metrics.json").exists()

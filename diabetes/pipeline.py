import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
MISSING = FEATURES[1:6]
SEED = 42

def zeros_to_nan(X):
    return X.replace(0, np.nan)

def models(seed=SEED):
    return {
        "logistic": LogisticRegression(max_iter=2000, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }

def make_pipeline(estimator):
    pre = ColumnTransformer([
        ("medical", Pipeline([
            ("zeros", FunctionTransformer(zeros_to_nan, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median")),
        ]), MISSING),
        ("other", "passthrough", [f for f in FEATURES if f not in MISSING]),
    ], verbose_feature_names_out=False)
    return Pipeline([("preprocess", pre), ("scale", StandardScaler()), ("model", estimator)])

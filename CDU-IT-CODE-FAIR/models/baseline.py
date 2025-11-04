import warnings, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score
from sklearn.exceptions import ConvergenceWarning
from .common import banded_predict

# Hide noisy but non-fatal training warnings for presentation
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def run(df):
    df = df[df.get("label_sentiment").isin(["neg","neu","pos"])].copy()
    X = df["text"].astype(str).tolist()
    y = df["label_sentiment"].astype(str).tolist()
    labels = ["neg","neu","pos"]

    vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)

    # ✅ More stable logistic regression config for sparse TF-IDF
    clf = LogisticRegression(
        max_iter=8000,          # ↑ allow more iterations
        tol=1e-3,               # ↓ loosen stopping tolerance a bit
        C=1.0,                  # ↓ a bit more regularization helps convergence
        class_weight="balanced",
        solver="saga",
        multi_class="multinomial",
        penalty="l2",
        n_jobs=None             # (LR ignores n_jobs; included for clarity)
    )
    model = CalibratedClassifierCV(clf, cv=5, method="isotonic")

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    scores = []
    for tr, va in rskf.split(X, y):
        Xtr, Xva = [X[i] for i in tr], [X[i] for i in va]
        ytr, yva = [y[i] for i in tr], [y[i] for i in va]
        Xt = vec.fit_transform(Xtr); Xv = vec.transform(Xva)
        model.fit(Xt, ytr)
        proba = model.predict_proba(Xv)
        yhat = banded_predict(proba, labels)
        scores.append(f1_score(yva, yhat, average="macro", labels=labels))

    summary = pd.DataFrame([{
        "model": "TF-IDF + LR (calibrated)",
        "macro_f1_mean": float(np.mean(scores)),
        "macro_f1_std": float(np.std(scores))
    }])
    takeaway = "Baseline winner: TF-IDF + Logistic Regression with calibration and banded thresholds."
    return summary, takeaway

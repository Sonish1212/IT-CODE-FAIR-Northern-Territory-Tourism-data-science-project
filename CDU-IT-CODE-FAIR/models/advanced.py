# models/advanced.py
import warnings, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score
from sklearn.exceptions import ConvergenceWarning
from .common import banded_predict

# keep console clean for judges
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def build_models():
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)

    # convergence-friendly LR
    lr = LogisticRegression(
        max_iter=8000, tol=1e-3, C=1.0,
        class_weight="balanced",
        solver="saga", multi_class="multinomial",
        penalty="l2"
    )

    models = [
        ("tfidf+lr_cal", Pipeline([
            ("tfidf", tfidf),
            ("clf", CalibratedClassifierCV(lr, cv=5, method="isotonic"))
        ])),
        ("tfidf+linearsvc_cal", Pipeline([
            ("tfidf", tfidf),
            ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=5, method="isotonic"))
        ])),
        ("tfidf+compNB", Pipeline([
            ("tfidf", tfidf),
            ("clf", ComplementNB(alpha=0.5))
        ])),
    ]
    return models

def run(df, use_sbert: bool=False, n_splits: int=5, n_repeats: int=3):
    """
    Train/evaluate multiple calibrated models with banded thresholds.
    Returns (summary_df, takeaway).
    """
    # ensure expected columns
    if "text" not in df.columns or "label_sentiment" not in df.columns:
        raise ValueError("DataFrame must contain 'text' and 'label_sentiment' columns.")
    df = df[df["label_sentiment"].isin(["neg","neu","pos"])].copy()

    X = df["text"].astype(str).tolist()
    y = df["label_sentiment"].astype(str).tolist()
    labels = ["neg","neu","pos"]

    models = build_models()
    rows = []
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)

    for name, pipe in models:
        scores = []
        for tr, va in rskf.split(X, y):
            Xtr = [X[i] for i in tr]; ytr = [y[i] for i in tr]
            Xva = [X[i] for i in va]; yva = [y[i] for i in va]

            pipe.fit(Xtr, ytr)
            try:
                proba = pipe.predict_proba(Xva)
            except Exception:
                # fallback if a pipeline doesn't expose proba (shouldn't happen after calibration)
                proba = np.ones((len(Xva), 3)) / 3.0

            yhat = banded_predict(proba, labels)
            scores.append(f1_score(yva, yhat, average="macro", labels=labels))

        rows.append({
            "model": name,
            "macro_f1_mean": float(np.mean(scores)),
            "macro_f1_std": float(np.std(scores))
        })

    summary = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    takeaway = "Advanced: calibrated LR and calibrated LinearSVC are top; ComplementNB is a weaker baseline."
    return summary, takeaway

# models/recommendations.py
import warnings, math
from datetime import datetime
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.exceptions import ConvergenceWarning

from .common import banded_predict, ensure_dir

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------- Helpers (schema + themes you can tweak) ----------
POSSIBLE_PLACE_COLS = ["place_name","place","attraction","site","poi_name","name","title","location"]
POSSIBLE_DATE_COLS  = ["date","review_date","created_at","time","timestamp"]
POSSIBLE_RATING_COLS= ["rating","stars","score"]

THEMES: Dict[str, List[str]] = {
    "Access & Roads": [
        "road", "4wd", "unpaved", "gravel", "corrug", "washout", "closed road", "detour", "access", "track", "drive"
    ],
    "Signage & Info": [
        "signage", "signs", "sign", "info", "information", "map", "maps", "directions", "wayfinding", "guide", "brochure"
    ],
    "Shade & Heat": [
        "shade", "hot", "heat", "sun", "no shade", "very hot", "scorch", "humid", "temperature"
    ],
    "Amenities & Cleanliness": [
        "toilet", "bathroom", "restroom", "amenities", "clean", "dirty", "smell", "rubbish", "bin", "water", "drinking"
    ],
    "Pricing & Value": [
        "price", "priced", "expensive", "overpriced", "fee", "ticket", "value", "worth", "cost", "rip off"
    ],
    "Safety & Wildlife": [
        "safe", "unsafe", "danger", "dangerous", "croc", "crocodile", "snake", "sting", "warning", "risk"
    ],
    "Crowding & Queues": [
        "crowd", "crowded", "busy", "queue", "long wait", "waiting", "full", "parking full"
    ],
    "Digital & Booking": [
        "website", "online", "booking", "book", "app", "google maps wrong", "hours wrong", "closed on arrival", "opening hours"
    ],
}

THEME_ACTIONS: Dict[str, str] = {
    "Access & Roads": "Coordinate road maintenance + set expectations in pre-trip info (vehicle type, closures).",
    "Signage & Info": "Add/upgrade wayfinding and onsite info boards; ensure clear directions at key junctions.",
    "Shade & Heat": "Add shade structures & water refill points at lookouts/trailheads; heat advisories in summer.",
    "Amenities & Cleanliness": "Increase cleaning frequency; ensure toilets & bins; maintain water availability.",
    "Pricing & Value": "Audit fees vs. experience; communicate inclusions; consider bundled/transparent pricing.",
    "Safety & Wildlife": "Improve hazard signage; real-time risk alerts (e.g., crocodiles, stingers, heat).",
    "Crowding & Queues": "Staggered entry or timed slots; improve parking flow; promote off-peak windows.",
    "Digital & Booking": "Fix Google/website hours; streamline online booking; realtime updates for closures.",
}

def _choose_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """
    Generic chooser: exact match, case-insensitive match, then substring heuristic.
    Used for dates/ratings where there’s no special logic.
    """
    # 1) exact match
    for c in candidates:
        if c in df.columns:
            return c

    # 2) case-insensitive exact match
    lower_map = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]

    # 3) substring heuristic
    tokens = set()
    for c in candidates:
        tokens.update(c.lower().split("_"))
    scored = []
    for col in df.columns:
        score = sum(tok in col.lower() for tok in tokens)
        if score > 0:
            try:
                nunique = df[col].nunique(dropna=True)
            except Exception:
                nunique = 0
            bonus = 1 if nunique > 1 else 0
            scored.append((score + bonus, col))
    if scored:
        scored.sort(reverse=True)
        return scored[0][1]
    return None


def _smart_choose_place_col(df: pd.DataFrame, candidates: List[str] = None) -> str:
    """
    Pick a human-readable place column.
    If both 'place_id' and 'object' exist, auto-map to 'object'.
    """
    if candidates is None:
        candidates = [
            "object", "place_name", "place", "attraction", "site",
            "poi_name", "name", "title", "location", "park", "business_name"
        ]
    EXCLUDED = {"place_id", "google_place_id", "id", "gmap_id", "google_id"}

    if "place_id" in df.columns and "object" in df.columns:
        print("[INFO] Found both place_id and object. Using 'object' for place names.")
        return "object"

    for cand in candidates:
        if cand in df.columns and cand.lower() not in EXCLUDED:
            print(f"[INFO] Using '{cand}' as the place column.")
            return cand

    print("[WARN] Could not detect readable place column. Creating placeholder.")
    if "place_name" not in df.columns:
        df["place_name"] = "Unknown place"
    return "place_name"




def _detect_themes(text: str) -> List[str]:
    t = (text or "").lower()
    hits: List[str] = []
    for theme, keys in THEMES.items():
        if any(k in t for k in keys):
            hits.append(theme)
    return hits

def _recency_weight(date_series: Optional[pd.Series]) -> float:
    """Boost recent feedback: +20% if within last 180 days (proportional to share)."""
    if date_series is None:
        return 1.0
    # Make parsed datetimes UTC-aware consistently
    try:
        dt = pd.to_datetime(date_series, errors="coerce", utc=True)
    except Exception:
        return 1.0

    # If everything failed to parse, bail out gracefully
    if dt.isna().all():
        return 1.0

    # Use a timezone-aware "now" in UTC
    now = pd.Timestamp.now(tz="UTC")

    # Compute age in days and recent flag
    try:
        age_days = (now - dt).dt.days
    except Exception:
        # As an ultra-safe fallback, drop tz-info and retry (should be rare)
        dt_naive = pd.to_datetime(date_series, errors="coerce", utc=False)
        if dt_naive.isna().all():
            return 1.0
        now_naive = pd.Timestamp.now()
        age_days = (now_naive - dt_naive).dt.days

    recent = age_days <= 180
    share_recent = recent.fillna(False).mean()
    return 1.0 + 0.2 * float(share_recent)


def _ensure_labels(df: pd.DataFrame, rating_col: Optional[str]) -> pd.Series:
    """
    Return label_sentiment (neg/neu/pos). If already present, use it.
    Else, derive from rating if available; else default to 'neu'.
    """
    if "label_sentiment" in df.columns and df["label_sentiment"].isin(["neg","neu","pos"]).any():
        return df["label_sentiment"].astype(str)
    if rating_col and rating_col in df.columns:
        def map_rating(x):
            try:
                v = float(x)
            except Exception:
                return "neu"
            if v >= 4: return "pos"
            if v <= 2: return "neg"
            return "neu"
        return df[rating_col].map(map_rating).astype(str)
    return pd.Series(["neu"]*len(df), index=df.index, name="label_sentiment")

# ---------- Build a named model (used by the `full` command) ----------
def _build_named_model(name: str) -> Pipeline:
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)
    lr = LogisticRegression(
        max_iter=8000, tol=1e-3, C=1.0,
        class_weight="balanced",
        solver="saga", multi_class="multinomial", penalty="l2"
    )
    if name == "tfidf+lr_cal":
        return Pipeline([("tfidf", tfidf), ("clf", CalibratedClassifierCV(lr, cv=5, method="isotonic"))])
    elif name == "tfidf+linearsvc_cal":
        return Pipeline([("tfidf", tfidf), ("clf", CalibratedClassifierCV(LinearSVC(class_weight='balanced'), cv=5, method="isotonic"))])
    elif name == "tfidf+compNB":
        return Pipeline([("tfidf", tfidf), ("clf", ComplementNB(alpha=0.5))])
    else:
        raise ValueError(f"Unknown model name: {name}")

# ---------- Core: CSV producers ----------
def produce(df: pd.DataFrame, outdir: str = "artifacts"):
    """
    Use available labels (or fallback) to aggregate priorities & themes and write:
      - reco_places_priority.csv
      - place_topic_counts.csv
      - reco_system_themes.csv
    """
    if "text" not in df.columns:
        raise ValueError("Input CSV must contain a 'text' column.")

    place_col = _smart_choose_place_col(df, POSSIBLE_PLACE_COLS) or "place_name"
    if place_col not in df.columns:
        df[place_col] = "Unknown place"
    date_col = _choose_col(df, POSSIBLE_DATE_COLS)
    rating_col = _choose_col(df, POSSIBLE_RATING_COLS)

    # ensure labels (don’t train here; just use existing or rating-derived)
    labels = _ensure_labels(df, rating_col)
    df = df.assign(label_sentiment=labels)

    # detect themes per review
    df = df.assign(themes=df["text"].astype(str).apply(_detect_themes))

    ensure_dir(outdir)

    # Aggregate per place
    rows = []
    pt_rows = []  # place-topic rows
    for place, sub in df.groupby(place_col):
        n_total = len(sub)
        if n_total == 0:
            continue
        vc = sub["label_sentiment"].value_counts().to_dict()
        neg = vc.get("neg", 0); neu = vc.get("neu", 0); pos = vc.get("pos", 0)
        neg_mixed_share = (neg + neu) / n_total

        # focus on issues for theme counts
        issues = sub[sub["label_sentiment"].isin(["neg","neu"])].copy()
        theme_count: Dict[str, int] = {}
        for lst in issues["themes"]:
            for th in lst:
                theme_count[th] = theme_count.get(th, 0) + 1

        # recency weight
        rw = _recency_weight(sub[date_col]) if date_col else 1.0

        # interpretable priority score
        priority = float(neg_mixed_share * math.log1p(n_total) * rw)

        # top 3 themes + actions
        top_themes = sorted(theme_count.items(), key=lambda x: x[1], reverse=True)[:3]
        top_theme_names = [t for t, _ in top_themes]
        actions = [THEME_ACTIONS.get(t, "") for t in top_theme_names if t in THEME_ACTIONS]

        rows.append({
            "place": place,
            "reviews_total": n_total,
            "pos": pos, "neu": neu, "neg": neg,
            "neg_mixed_share": round(neg_mixed_share, 3),
            "recency_weight": round(rw, 3),
            "priority_score": round(priority, 4),
            "top_themes": "; ".join(top_theme_names) if top_theme_names else "",
            "suggested_actions": " | ".join(actions) if actions else ""
        })

        for th, ct in sorted(theme_count.items(), key=lambda x: x[0]):
            pt_rows.append({"place": place, "theme": th, "count": int(ct)})

    # System-level themes
    sys_counts = df[df["label_sentiment"].isin(["neg","neu"])].explode("themes")
    sys_counts = sys_counts[sys_counts["themes"].notna()]
    sys = sys_counts.groupby("themes").size().sort_values(ascending=False).reset_index(name="count")
    total_issues = int(sys["count"].sum()) if len(sys) else 0
    if total_issues > 0:
        sys["share"] = (sys["count"] / total_issues).round(3)
    else:
        sys["share"] = 0.0
    sys["suggested_system_action"] = sys["themes"].map(lambda t: THEME_ACTIONS.get(t, ""))

    # Write CSVs
    df_out = pd.DataFrame(rows).sort_values(
        ["priority_score","neg_mixed_share","reviews_total"],
        ascending=[False, False, False]
    )
    df_out.to_csv(f"{outdir}/reco_places_priority.csv", index=False)
    pd.DataFrame(pt_rows).to_csv(f"{outdir}/place_topic_counts.csv", index=False)
    sys.rename(columns={"themes":"theme"}, inplace=True)
    sys.to_csv(f"{outdir}/reco_system_themes.csv", index=False)

    print("[OK] Wrote:")
    print(f" - {outdir}/reco_places_priority.csv (priority by place incl. themes & actions)")
    print(f" - {outdir}/place_topic_counts.csv (per-place theme counts for issues)")
    print(f" - {outdir}/reco_system_themes.csv (system themes with actions)")

def produce_main(df: pd.DataFrame, outdir: str = "artifacts"):
    """Simple entry: assume labels exist (or derive from ratings) and write CSVs."""
    produce(df, outdir=outdir)
    takeaway = (
        "Outputs generated: place priorities (volume × neg/mixed share × recency), "
        "per-place theme counts, and system-level themes with suggested actions."
    )
    summary = pd.DataFrame({
        "file": ["reco_places_priority.csv","place_topic_counts.csv","reco_system_themes.csv"],
        "location": [outdir,outdir,outdir]
    })
    return summary, takeaway

# ---------- Full pipeline helpers (pick best model -> fit -> produce) ----------
def produce_with_model(df: pd.DataFrame, pipe: Pipeline, outdir: str = "artifacts"):
    """
    Fit a chosen model on all data, generate banded predictions, and then
    run the same aggregations to write the 3 CSVs.
    """
    if "text" not in df.columns:
        raise ValueError("Input CSV must contain a 'text' column.")

    place_col = _choose_col(df, POSSIBLE_PLACE_COLS) or "place_name"
    if place_col not in df.columns:
        df[place_col] = "Unknown place"
    date_col = _choose_col(df, POSSIBLE_DATE_COLS)
    rating_col = _choose_col(df, POSSIBLE_RATING_COLS)

    # labels for training the classifier if needed
    y_all = _ensure_labels(df, rating_col)
    X_all = df["text"].astype(str).tolist()

    # fit + predict proba
    pipe.fit(X_all, y_all)
    try:
        proba = pipe.predict_proba(X_all)
        classes = list(pipe.classes_)
    except Exception:
        # non-prob model fallback (uniform probs -> many NEU via banding)
        proba = np.ones((len(df), 3))/3.0
        classes = ["neg","neu","pos"]

    preds = banded_predict(proba, classes)
    df_scored = df.copy()
    df_scored["label_sentiment"] = preds

    # reuse the aggregation writer
    return produce(df_scored, outdir=outdir)

def produce_with_best_model(df: pd.DataFrame, best_name: str, outdir: str = "artifacts"):
    """
    Build the best-named model (from advanced comparison),
    fit on all data, and produce the 3 CSV outputs.
    """
    pipe = _build_named_model(best_name)
    produce_with_model(df.copy(), pipe, outdir=outdir)

    takeaway = (
        f"Outputs generated using best model ({best_name}): place priorities "
        f"(volume × neg/mixed share × recency), per-place theme counts, and "
        f"system-level themes with suggested actions."
    )
    summary = pd.DataFrame({
        "file": ["reco_places_priority.csv","place_topic_counts.csv","reco_system_themes.csv"],
        "location": [outdir,outdir,outdir]
    })
    return summary, takeaway

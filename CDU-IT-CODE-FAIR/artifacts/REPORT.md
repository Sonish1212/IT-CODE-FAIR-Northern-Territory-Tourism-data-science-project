# Model Comparison (Repeated Stratified CV)

Metric: **Macro-F1** (mean ± std) across classes {neg, neu, pos}.

| file                     | location   |
|:-------------------------|:-----------|
| reco_places_priority.csv | artifacts  |
| place_topic_counts.csv   | artifacts  |
| reco_system_themes.csv   | artifacts  |

**Takeaway**

Best model: tfidf+lr_cal. Outputs generated using best model (tfidf+lr_cal): place priorities (volume × neg/mixed share × recency), per-place theme counts, and system-level themes with suggested actions.

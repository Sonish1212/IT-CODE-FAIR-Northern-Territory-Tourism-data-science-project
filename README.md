
# 🧭 NT Tourism Data Intelligence — Turning Visitor Reviews into Action

## 🌏 Project Overview
This project transforms **real visitor reviews and comments** from multiple online sources into **data-driven insights and actionable recommendations** to strengthen Northern Territory tourism planning.  
It combines **machine learning**, **natural language processing (NLP)**, and **business intelligence (Power BI)** to identify what visitors love, where they face issues, and what actions can make NT a stronger tourism hub.

---

## 🧩 Key Components

### **1. Data Collection (`collect_nt_reviews.py`)**
- Gathers reviews and comments from:  
  🗺 Google Maps • 📺 YouTube • 📰 Travel Blogs  
- Uses APIs (Google Places, YouTube Data API) and RSS scraping to collect text, ratings, timestamps, and authors.  
- Outputs: **`nt_reviews.csv`** (raw dataset)

### **2. Data Preprocessing (`preprocess.py`)**
- Cleans and normalizes reviews (removes emojis, duplicates, URLs, PII).  
- Adds metadata: word count, season, recency, source.  
- Generates sentiment labels from star ratings (1–2 = neg, 3 = neu, 4–5 = pos).  
- Outputs: **`nt_reviews_clean.csv`** (ready for modeling)

### **3. Modeling & Evaluation**
#### **Baseline (`baseline.py`)**
- TF-IDF + Calibrated Logistic Regression  
- Custom “banded prediction” thresholds for neutral confidence zone  
- Evaluated using Repeated Stratified K-Fold CV (Macro-F1 score)

#### **Advanced (`advanced.py`)**
- Compares multiple models:  
  - Calibrated Logistic Regression  
  - Calibrated Linear SVM  
  - Complement Naïve Bayes  
- Logistic Regression achieved best Macro-F1 (~0.76)  
- Selects final sentiment engine for recommendations

### **4. Action Generation (`recommendations.py`)**
- Aggregates review sentiments and themes (e.g., roads, shade, amenities).  
- Calculates **priority score** per place using sentiment mix, review volume, and recency.  
- Produces actionable outputs for Power BI dashboards:  
  - 🟩 `reco_places_priority.csv` → Attraction-level priorities  
  - 🟨 `place_topic_counts.csv` → Theme frequency by place  
  - 🟥 `reco_system_themes.csv` → Territory-wide system issues & recommended actions

---

## 📊 Sample Insights

| Place | Priority Score | Top Themes | Suggested Actions |
|:------|:----------------|:-------------|:----------------|
| Mindil Beach | 0.68 | Shade & Heat, Crowding | Add shade, manage peak hours |
| Kakadu National Park | 0.75 | Roads, Signage | Improve access roads, update maps |
| Litchfield Park | 0.71 | Amenities | Increase cleaning frequency |

---

## 🧠 Tools & Techniques
- **Python** – data collection, cleaning, and modeling  
- **Scikit-learn** – TF-IDF, Logistic Regression, SVM, Naïve Bayes  
- **Pandas / NumPy** – preprocessing and aggregation  
- **APIs** – Google Places, YouTube Data  
- **Power BI** – data visualization and recommendation dashboards

---

## 🚀 Results
- Integrated data from 3 public review sources  
- Built calibrated sentiment model with balanced precision & recall  
- Delivered actionable CSVs powering Power BI dashboards  
- Provided both **place-level** and **system-level** recommendations for NT Tourism

---

## 🏁 How to Run
```bash
# 1️⃣ Collect raw data
python collect_nt_reviews.py --output nt_reviews.csv

# 2️⃣ Preprocess data
python preprocess.py --in nt_reviews.csv --out nt_reviews_clean.csv

# 3️⃣ Train & evaluate models
python advanced.py

# 4️⃣ Generate recommendations
python recommendations.py --in nt_reviews_clean.csv --model best
```

---

## 📂 Output Files

| File | Description |
|:------|:--------------|
| `nt_reviews.csv` | Raw collected reviews (Google, YouTube, Blogs) |
| `nt_reviews_clean.csv` | Cleaned and labeled dataset |
| `reco_places_priority.csv` | Attraction-level priorities and actions |
| `place_topic_counts.csv` | Theme frequency by place |
| `reco_system_themes.csv` | System-level aggregated themes |

---


## 💡 Summary
> This project shows how real-world data science can support tourism decision-making.  
> It combines technical rigor (APIs, NLP, modeling) with practical outcomes (recommendations and dashboards) — transforming raw visitor feedback into insights that directly benefit local communities and tourism strategy.

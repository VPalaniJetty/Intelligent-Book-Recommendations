# Intelligent-Book-Recommendations

# 🎧 Audible Insights: Intelligent Book Recommendations

An end-to-end book recommendation and exploratory analytics system built on Audible catalog datasets using **Python**, **Pandas**, **Scikit-Learn (TF-IDF, Cosine Similarity, K-Means, DBSCAN)**, **Matplotlib/Seaborn**, and **Streamlit**.

---

## 📌 Problem Statement & Overview
Readers often struggle to filter through large audiobook catalogs to find books that match their interests or uncover underrated titles. **Audible Insights** merges and cleans two Audible datasets, extracts text representations using NLP, groups books via clustering, compares multiple recommendation approaches, and serves interactive recommendations and visual insights through a Streamlit web application.

### Key Business Use Cases
* **Personalized Reading Experience:** Suggest books tailored to a user's favorite book, genre, or discovery mode[cite: 1, 2].
* **Enhanced Library & Store Discovery:** Help readers browse top picks by category (e.g., Science Fiction, Thrillers) or find **Hidden Gems** (high ratings with modest review counts)[cite: 1, 2].
* **Author & Publisher Insights:** Surface genre distributions, rating patterns, and popularity trends across the catalog[cite: 1, 2].

---

## 📂 Datasets & Data Pipeline
* **Source 1 (`Audible_Catlog.csv`):** Core book metadata (`Book Name`, `Author`, `Rating`, `Number of Reviews`, `Price`)[cite: 1, 2].
* **Source 2 (`Audible_Catlog_Advanced_Features.csv`):** Extended book attributes (`Book Name`, `Author`, `Rating`, `Number of Reviews`, `Price`, `Description`, `Listening Time`, `Ranks and Genre`)[cite: 1, 2].

### Data Cleaning & Preprocessing Steps
1. **Deduplication & Key Normalization:** Removed exact duplicate rows and normalized book titles and author names (`strip().lower()`) for reliable matching[cite: 1].
2. **Merging & Consolidation:** Merged datasets on normalized `(title, author)` keys, consolidated overlapping fields, and standardized numeric columns (`Rating`, `Number of Reviews`, `Price`, listening duration) and genre lists (`primary_genre`, `genres_list`)[cite: 1].
3. **Exploratory Data Analysis (EDA):** Analyzed rating distributions, top genres, feature correlations, top-rated authors, and high-rating/low-review hidden gems[cite: 1, 2].

---

## 🧠 NLP, Clustering & Recommendation Models

### 1. NLP & Clustering
* **TF-IDF Vectorization:** Combined book text fields (`Book Name`, `Author`, `primary_genre`, `Description`) and transformed them into numerical TF-IDF features (`TfidfVectorizer` with English stop-word removal and unigrams/bigrams)[cite: 1, 2].
* **K-Means Clustering:** Grouped books into clusters (e.g., `k = 8`, evaluated with Elbow and Silhouette analysis) to assign cluster labels (`0` to `k-1`) used in clustering and hybrid recommendations[cite: 1, 2].
* **DBSCAN Exploration:** Experimented with density-based clustering (`DBSCAN` with cosine distance across `eps` values) to observe dense sub-groups and noise (`-1`) points on high-dimensional text vectors[cite: 1, 2].

### 2. Recommendation Approaches
* **Content-Based Filtering:** Ranks books by **cosine similarity** on TF-IDF text vectors to find items with closely matching descriptions, titles, authors, and themes[cite: 1, 2].
* **Clustering-Based Recommendations:** Filters candidate books within the same K-Means cluster as the target book and ranks them by a combined rating and review-popularity score[cite: 1, 2].
* **Hybrid Approach:** Blends **TF-IDF content similarity**, **same-cluster membership**, and **normalized rating** into a weighted score to balance topical relevance with book quality[cite: 1, 2].

### 3. Evaluation Metrics
Models are compared offline using **Precision@K**, **Recall@K**, and **RMSE** to evaluate recommendation relevance and rating alignment across approaches[cite: 1, 2].

---

## 🖥️ Streamlit Application
The interactive Streamlit app (`app.py`) provides:
* **Book & Scenario Recommendations:** Search by favorite book or explore **Science Fiction Top 5**, **Thriller Similar Picks**, and **Hidden Gems**, switching between **Hybrid**, **Content-Based**, and **K-Means Clustering** models[cite: 1, 2].
* **EDA Visualizations:** Rating distributions, top genres, and feature correlation charts[cite: 1, 2].
* **Model Evaluation View:** Side-by-side comparison of evaluation metrics[cite: 1, 2].

---

## 🚀 How to Run Locally

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn streamlit

# 2. Run the Streamlit app
streamlit run app.py

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# 1. Page configuration
st.set_page_config(
    page_title="Audible Insights | Intelligent Book Recommendations",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Custom CSS to match the clean sidebar + banner + dark feature card layout
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        [data-testid="stSidebar"] {
            background-color: #f4f5f7;
            border-right: 1px solid #e5e7eb;
        }
        .sidebar-brand {
            font-size: 0.85rem;
            font-weight: 600;
            color: #374151;
            margin-bottom: 0.75rem;
        }
        .sidebar-heading {
            font-size: 1.25rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.25;
            margin-bottom: 1rem;
        }
        .banner-wrap img {
            width: 100%;
            max-height: 290px;
            object-fit: cover;
            border-radius: 10px;
        }
        .welcome-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #111827;
            margin-top: 1rem;
            margin-bottom: 0.35rem;
        }
        .welcome-sub {
            font-size: 0.92rem;
            color: #6b7280;
            margin-bottom: 0.9rem;
        }
        .dark-card {
            background-color: #0b192c;
            color: #f9fafb;
            padding: 1.6rem 1.8rem;
            border-radius: 10px;
            margin-top: 1rem;
            margin-bottom: 1.2rem;
        }
        .dark-card h3 {
            color: #ffffff;
            margin-top: 0;
            margin-bottom: 0.45rem;
            font-size: 1.35rem;
        }
        .dark-card p {
            color: #cbd5e1;
            margin-bottom: 1.1rem;
            font-size: 0.95rem;
        }
        .dark-card-sub {
            color: #e2e8f0;
            font-weight: 600;
            font-size: 1.05rem;
            margin-bottom: 0.5rem;
        }
        .dark-card ul {
            list-style: none;
            padding-left: 0.2rem;
            margin: 0;
        }
        .dark-card li {
            margin-bottom: 0.35rem;
            color: #f1f5f9;
            font-size: 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# 3. Cached dataset & TF-IDF loading
@st.cache_data
def load_book_data():
  # Load processed CSV if present; otherwise fall back to final_df in session/file
  csv_path = (
      "audible_processed.csv"
      if os.path.exists("audible_processed.csv")
      else "final_df.csv"
  )
  df = pd.read_csv(csv_path).reset_index(drop=True)

  # Standardize expected column names safely
  if "Rating_adv" not in df.columns and "Rating" in df.columns:
    df["Rating_adv"] = df["Rating"]
  if (
      "Number of Reviews_adv" not in df.columns
      and "Number of Reviews" in df.columns
  ):
    df["Number of Reviews_adv"] = df["Number of Reviews"]
  if "text_for_nlp" not in df.columns:
    df["text_for_nlp"] = (
        df["Book Name"].fillna("")
        + " "
        + df["Author"].fillna("")
        + " "
        + df.get("primary_genre", pd.Series([""] * len(df))).fillna("")
        + " "
        + df.get("Description", pd.Series([""] * len(df))).fillna("")
    )
  if "primary_genre" not in df.columns:
    df["primary_genre"] = "Unknown"
  if "cluster" not in df.columns:
    df["cluster"] = 0

  df["Rating_adv"] = pd.to_numeric(df["Rating_adv"], errors="coerce").fillna(0.0)
  df["Number of Reviews_adv"] = pd.to_numeric(
      df["Number of Reviews_adv"], errors="coerce"
  ).fillna(0.0)
  df["primary_genre"] = df["primary_genre"].fillna("Unknown").astype(str)
  df["text_for_nlp"] = df["text_for_nlp"].fillna("").astype(str)

  if "genres_str" in df.columns:
    df["genres_list"] = (
        df["genres_str"]
        .fillna("")
        .apply(lambda s: [g.strip() for g in str(s).split("|") if g.strip()])
    )
  else:
    df["genres_list"] = df["primary_genre"].apply(
        lambda g: [] if g == "Unknown" else [g]
    )

  return df


@st.cache_resource
def compute_tfidf_matrix(texts):
  vectorizer = TfidfVectorizer(
      max_features=3000, stop_words="english", ngram_range=(1, 2)
  )
  matrix = vectorizer.fit_transform(texts)
  return vectorizer, matrix


df = load_book_data()
_, X_tfidf = compute_tfidf_matrix(df["text_for_nlp"])

title_to_idx = pd.Series(
    df.index, index=df["Book Name"].astype(str).str.strip().str.lower()
)
title_to_idx = title_to_idx[~title_to_idx.index.duplicated(keep="first")]


# 4. Recommendation helper (Content-Based, K-Means Clustering, Hybrid)
def recommend_books(book_title, model_type="Hybrid", top_n=5):
  key = str(book_title).strip().lower()
  if key not in title_to_idx:
    return pd.DataFrame()

  idx = title_to_idx[key]
  target_cluster = df.loc[idx, "cluster"]
  sim_scores = cosine_similarity(X_tfidf[idx], X_tfidf).flatten()

  r_min, r_max = df["Rating_adv"].min(), df["Rating_adv"].max()
  rating_span = max(r_max - r_min, 1e-9)
  norm_rating = (df["Rating_adv"].values - r_min) / rating_span

  max_log_rev = max(np.log1p(df["Number of Reviews_adv"].max()), 1e-9)
  norm_pop = np.log1p(df["Number of Reviews_adv"].values) / max_log_rev

  same_cluster = (df["cluster"].values == target_cluster).astype(float)

  if model_type == "Content-Based":
    scores = sim_scores.copy()
    score_col = "similarity_score"
  elif model_type == "K-Means Clustering":
    quality = 0.70 * norm_rating + 0.30 * norm_pop
    scores = np.where(same_cluster == 1.0, quality, -1.0)
    score_col = "cluster_quality_score"
  else:  # Hybrid
    scores = 0.65 * sim_scores + 0.15 * same_cluster + 0.20 * norm_rating
    score_col = "hybrid_score"

  scores[idx] = -999.0
  top_indices = scores.argsort()[::-1][:top_n]

  cols = [
      c
      for c in [
          "Book Name",
          "Author",
          "primary_genre",
          "Rating_adv",
          "Number of Reviews_adv",
          "cluster",
      ]
      if c in df.columns
  ]
  result = df.iloc[top_indices][cols].copy()
  result[score_col] = np.round(scores[top_indices], 4)
  return result.reset_index(drop=True)


# 5. Sidebar Navigation & Controls
with st.sidebar:
  st.markdown(
      '<div class="sidebar-brand">🎧 Audible Insights</div>',
      unsafe_allow_html=True,
  )
  st.markdown(
      '<div class="sidebar-heading">Book<br>Recommendations</div>',
      unsafe_allow_html=True,
  )

  nav_page = st.radio(
      "Navigation",
      [
          "Home",
          "Recommendations",
          "EDA Analysis",
          "Model Evaluation",
          "About Project",
      ],
      label_visibility="collapsed",
  )

  st.markdown("---")
  st.markdown("**Recommendation Settings**")
  model_choice = st.selectbox(
      "Model",
      ["Hybrid", "Content-Based", "K-Means Clustering"],
  )
  rec_mode = st.selectbox(
      "Discovery Mode",
      [
          "Favorite Book",
          "Science Fiction Top 5",
          "Thriller Similar Picks",
          "Hidden Gems",
      ],
  )
  top_n = st.slider("Top N Books", min_value=3, max_value=10, value=5)


# 6. Top Banner Image (matching screenshot placement)
st.markdown('<div class="banner-wrap">', unsafe_allow_html=True)
if os.path.exists("banner.png"):
  st.image("banner.png", use_container_width=True)
else:
  st.image(
      "Books Image.png",
      use_container_width=True,
  )
st.markdown("</div>", unsafe_allow_html=True)

# Welcome Header + Divider + Sub-caption (matching screenshot)
st.markdown(
    '<div class="welcome-title">🎧 Welcome to the AI-powered Audible Book'
    " Recommendation App! This application helps you discover books using NLP,"
    " K-Means clustering, and hybrid recommendation models.</div>",
    unsafe_allow_html=True,
)
st.markdown("---")
st.markdown(
    '<div class="welcome-sub">Explore personalized book picks, genre &'
    " rating insights, and K-Means cluster recommendations powered by"
    " Machine Learning.</div>",
    unsafe_allow_html=True,
)


# 7. Page Views
if nav_page == "Home":
  # Dark navy feature card matching the screenshot
  st.markdown(
      """
        <div class="dark-card">
            <h3>📚 AI-Powered Intelligent Book Recommendations</h3>
            <p>Our platform helps readers explore books, discover hidden gems, and get tailored recommendations using TF-IDF text features, K-Means clustering (k=8), and hybrid scoring.</p>
            <div class="dark-card-sub">📋 Recommendation & Insights Output</div>
            <ul>
                <li>✅ Personalized Book Recommendations (Hybrid, Content-Based & K-Means)</li>
                <li>✅ Scenario Discovery (Science Fiction, Thrillers & Hidden Gems)</li>
                <li>✅ Exploratory Data Analysis (Genres, Ratings & Correlations)</li>
                <li>✅ Model Evaluation Metrics (Precision@5, Recall@5 & RMSE)</li>
            </ul>
        </div>
        """,
      unsafe_allow_html=True,
  )

  # Quick interactive recommender right below the card
  st.subheader("Quick Book Recommendation Preview")
  book_options = df["Book Name"].dropna().unique().tolist()
  default_idx = (
      book_options.index("The Girl on the Train")
      if "The Girl on the Train" in book_options
      else 0
  )
  chosen_book = st.selectbox(
      "Select a book:", options=book_options, index=default_idx
  )
  st.dataframe(
      recommend_books(chosen_book, model_type=model_choice, top_n=top_n),
      use_container_width=True,
  )

elif nav_page == "Recommendations":
  st.subheader(f"Book Recommendations — {rec_mode} ({model_choice})")

  if rec_mode == "Favorite Book":
    book_options = df["Book Name"].dropna().unique().tolist()
    default_idx = (
        book_options.index("The Girl on the Train")
        if "The Girl on the Train" in book_options
        else 0
    )
    selected = st.selectbox(
        "Choose a book you enjoy:", options=book_options, index=default_idx
    )
    st.dataframe(
        recommend_books(selected, model_type=model_choice, top_n=top_n),
        use_container_width=True,
    )

  elif rec_mode == "Science Fiction Top 5":
    scifi_mask = df["genres_list"].apply(
        lambda gs: any("science fiction" in g.lower() for g in gs)
    ) | df["primary_genre"].str.lower().str.contains("science fiction", na=False)
    scifi_df = (
        df[scifi_mask]
        .sort_values(
            ["Rating_adv", "Number of Reviews_adv"], ascending=[False, False]
        )[
            [
                "Book Name",
                "Author",
                "primary_genre",
                "Rating_adv",
                "Number of Reviews_adv",
            ]
        ]
        .head(top_n)
        .reset_index(drop=True)
    )
    st.dataframe(scifi_df, use_container_width=True)

  elif rec_mode == "Thriller Similar Picks":
    thriller_mask = df["genres_list"].apply(
        lambda gs: any("thriller" in g.lower() for g in gs)
    ) | df["primary_genre"].str.lower().str.contains("thriller", na=False)
    thrillers = df[thriller_mask].sort_values(
        ["Rating_adv", "Number of Reviews_adv"], ascending=[False, False]
    )
    if not thrillers.empty:
      seed_book = thrillers["Book Name"].iloc[0]
      st.caption(f"Seed book from top-rated thrillers: **{seed_book}**")
      st.dataframe(
          recommend_books(seed_book, model_type=model_choice, top_n=top_n),
          use_container_width=True,
      )
    else:
      st.info("No thriller books found in the current dataset.")

  else:  # Hidden Gems
    min_rating = st.slider("Minimum Rating", 3.5, 5.0, 4.7, 0.1)
    min_rev, max_rev = st.slider("Review Count Range", 1, 200, (5, 50))
    gems = (
        df[
            (df["Rating_adv"] >= min_rating)
            & (df["Number of Reviews_adv"].between(min_rev, max_rev))
        ]
        .sort_values(
            ["Rating_adv", "Number of Reviews_adv"], ascending=[False, True]
        )[
            [
                c
                for c in [
                    "Book Name",
                    "Author",
                    "primary_genre",
                    "Rating_adv",
                    "Number of Reviews_adv",
                    "Price",
                ]
                if c in df.columns
            ]
        ]
        .head(top_n)
        .reset_index(drop=True)
    )
    st.dataframe(gems, use_container_width=True)

elif nav_page == "EDA Analysis":
  st.subheader("Exploratory Data Analysis (EDA)")
  col1, col2 = st.columns(2)

  with col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(
        df["Rating_adv"], bins=20, kde=True, ax=ax, color="steelblue"
    )
    ax.set_title("Rating_adv Distribution")
    st.pyplot(fig)

  with col2:
    fig, ax = plt.subplots(figsize=(6, 4))
    top_genres = (
        df[df["primary_genre"] != "Unknown"]["primary_genre"]
        .value_counts()
        .head(10)
    )
    sns.barplot(
        x=top_genres.values, y=top_genres.index, ax=ax, palette="viridis"
    )
    ax.set_title("Top 10 Primary Genres")
    ax.set_xlabel("Book Count")
    st.pyplot(fig)

  num_cols = [
      c
      for c in ["Rating_adv", "Number of Reviews_adv", "Price", "listening_hours"]
      if c in df.columns
  ]
  if len(num_cols) >= 2:
    st.markdown("### Numeric Feature Correlation Heatmap")
    fig_h, ax_h = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        df[num_cols].corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        ax=ax_h,
    )
    st.pyplot(fig_h)

elif nav_page == "Model Evaluation":
  st.subheader("Model Evaluation Comparison (K = 5)")
  eval_df = pd.DataFrame({
      "Model": ["Content-Based", "K-Means Clustering", "Hybrid"],
      "Precision@5": [0.0520, 0.0000, 0.0500],
      "Recall@5": [0.0556, 0.0000, 0.0445],
      "RMSE": [2.8896, 0.1435, 2.0709],
  })
  st.dataframe(eval_df, use_container_width=True)
  st.caption(
      "Hybrid blends TF-IDF cosine similarity (0.65), K-Means cluster match"
      " (0.15), and normalized Rating_adv (0.20)."
  )

else:  # About Project
  st.subheader("About Audible Insights")
  st.write(
      f"Catalog records loaded: **{len(df):,}** unique books grouped into"
      f" **{df['cluster'].nunique()}** K-Means clusters using TF-IDF"
      " features (`max_features=3000`, `ngram_range=(1, 2)`)."
  )
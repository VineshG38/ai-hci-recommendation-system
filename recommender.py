"""
Project: AI/HCI Recommendation System
Purpose: Item-item collaborative filtering using cosine similarity.
Author: <Your Name>
Date: 2026-02-13
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from data_utils import load_ratings, load_movies

def build_user_item_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Rows: users, Columns: movies, Values: ratings (0 if unrated)
    """
    return ratings.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating",
        fill_value=0
    )

def compute_item_similarity(user_item: pd.DataFrame) -> np.ndarray:
    """
    Cosine similarity between item vectors (movies).
    """
    item_vectors = user_item.values.T  # shape: (n_items, n_users)
    return cosine_similarity(item_vectors)

def recommend_movies(user_id: int, top_n: int = 10, min_rating_count: int = 30) -> pd.DataFrame:
    """
    Recommend top_n movies to a user using weighted sum of item similarities.
    - Excludes already-rated movies
    - Applies popularity filter (min_rating_count) for stability
    """
    ratings = load_ratings()
    movies = load_movies()

    user_item = build_user_item_matrix(ratings)

    if user_id not in user_item.index:
        return pd.DataFrame(columns=["movie_id", "title", "score"])

    sim = compute_item_similarity(user_item)
    movie_ids = user_item.columns.to_list()

    # Popularity filter: keep items with enough ratings
    rating_counts = ratings.groupby("movie_id")["rating"].count()
    eligible = set(rating_counts[rating_counts >= min_rating_count].index)

    # User vector
    user_ratings = user_item.loc[user_id].values
    rated_mask = user_ratings > 0
    rated_indices = np.where(rated_mask)[0]

    # If user has no ratings, can't personalize
    if rated_indices.size == 0:
        return pd.DataFrame(columns=["movie_id", "title", "score"])

    scores = np.zeros(len(movie_ids), dtype=float)

    # Weighted score by similarity to items the user rated
    for idx in rated_indices:
        scores += sim[idx] * user_ratings[idx]

    # Do not recommend already-rated
    scores[rated_mask] = -np.inf

    # Remove low-popularity items
    for i, mid in enumerate(movie_ids):
        if mid not in eligible:
            scores[i] = -np.inf

    top_idx = np.argsort(scores)[::-1]
    recs = []
    for i in top_idx:
        if len(recs) >= top_n:
            break
        if np.isfinite(scores[i]):
            recs.append((movie_ids[i], float(scores[i])))

    out = pd.DataFrame(recs, columns=["movie_id", "score"])
    out = out.merge(movies, on="movie_id", how="left")
    out["score"] = out["score"].round(3)

    return out[["movie_id", "title", "score"]]

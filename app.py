"""
Project: AI/HCI Recommendation System
Purpose: Streamlit GUI for the recommender system.
Author: <Your Name>
Date: 2026-02-13
"""

import streamlit as st
from recommender import recommend_movies

st.set_page_config(page_title="AI/HCI Recommender", page_icon="🎬", layout="centered")

st.title("🎬 AI/HCI Recommendation System")
st.write(
    "This project uses **item-item cosine similarity** (collaborative filtering) on the **MovieLens 100K** dataset.\n\n"
    "Enter a **User ID** to get recommendations."
)

user_id = st.number_input("User ID (1 to 943)", min_value=1, max_value=943, value=196)
top_n = st.slider("Top N recommendations", 5, 20, 10)
min_count = st.slider("Minimum rating count (popularity filter)", 5, 100, 30)

if st.button("Recommend"):
    with st.spinner("Generating recommendations..."):
        df = recommend_movies(int(user_id), top_n=int(top_n), min_rating_count=int(min_count))

    if df.empty:
        st.warning("No recommendations found for this user (or user has no ratings). Try another User ID like 196, 50, 7.")
    else:
        st.success(f"Top {top_n} recommendations for User {user_id}")
        st.dataframe(df, use_container_width=True)

st.caption(
    "HCI features: interactive inputs (user ID, Top-N slider, popularity filter), "
    "clear output table, and constraints to reduce user errors."
)

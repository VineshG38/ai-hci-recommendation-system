"""
Project: AI/HCI Recommendation System
Purpose: Download and load MovieLens 100K dataset automatically.
Author: <Your Name>
Date: 2026-02-13
"""

import os
import zipfile
import requests
import pandas as pd

DATA_DIR = "data"
ZIP_PATH = os.path.join(DATA_DIR, "ml-100k.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-100k")

ML_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

def download_movielens_100k():
    os.makedirs(DATA_DIR, exist_ok=True)

    # already extracted?
    if os.path.exists(os.path.join(EXTRACT_DIR, "u.data")) and os.path.exists(os.path.join(EXTRACT_DIR, "u.item")):
        return

    # download zip if missing
    if not os.path.exists(ZIP_PATH):
        r = requests.get(ML_100K_URL, stream=True, timeout=60)
        r.raise_for_status()
        with open(ZIP_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    # extract
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATA_DIR)

def load_ratings():
    download_movielens_100k()
    ratings_path = os.path.join(EXTRACT_DIR, "u.data")
    df = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1"
    )
    return df

def load_movies():
    download_movielens_100k()
    movies_path = os.path.join(EXTRACT_DIR, "u.item")

    cols = ["movie_id", "title"] + [f"col_{i}" for i in range(3, 25)]
    df = pd.read_csv(movies_path, sep="|", names=cols, encoding="latin-1", header=None)
    return df[["movie_id", "title"]]

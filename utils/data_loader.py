import os
import zipfile
import requests
import numpy as np
import pandas as pd

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def download_movielens():
    """Download MovieLens if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "ml-100k.zip")
    extract_path = os.path.join(DATA_DIR, "ml-100k")

    if os.path.exists(extract_path):
        return extract_path

    print("Downloading MovieLens 100K...")
    r = requests.get(MOVIELENS_URL, stream=True, timeout=60)
    with open(zip_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATA_DIR)

    os.remove(zip_path)
    print("Download complete.")
    return extract_path


def load_movies(data_path):
    """Load movie metadata."""
    movie_cols = [
        "movie_id", "title", "release_date", "video_release_date", "imdb_url",
        "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
    ]
    movies = pd.read_csv(
        os.path.join(data_path, "u.item"),
        sep="|", encoding="latin-1", names=movie_cols, usecols=range(24)
    )
    return movies


def load_ratings(data_path):
    """Load user ratings."""
    ratings = pd.read_csv(
        os.path.join(data_path, "u.data"),
        sep="\t", names=["user_id", "movie_id", "rating", "timestamp"]
    )
    return ratings


def compute_movie_features(movies, ratings):
    """
    Compute features for each movie:
    - avg_rating   : mean rating (1-10, normalized from 1-5)
    - popularity   : normalized vote count (0-1)
    - genre_vector : binary genre flags
    Returns a merged DataFrame.
    """
    genre_cols = [
        "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
    ]

    agg = ratings.groupby("movie_id").agg(
        avg_rating=("rating", "mean"),
        vote_count=("rating", "count")
    ).reset_index()

    # Scale avg_rating to 1-10
    agg["avg_rating_scaled"] = agg["avg_rating"] * 2

    # Normalize popularity to 0-1
    max_votes = agg["vote_count"].max()
    agg["popularity"] = agg["vote_count"] / max_votes

    df = movies.merge(agg, on="movie_id", how="inner")
    df = df[["movie_id", "title"] + genre_cols + ["avg_rating_scaled", "popularity", "vote_count"]]
    df = df.rename(columns={"avg_rating_scaled": "avg_rating"})
    df = df.dropna(subset=["avg_rating", "popularity"])
    df = df[df["vote_count"] >= 20]  # Filter low-count movies
    df = df.reset_index(drop=True)
    return df, genre_cols


def get_genre_match(movie_row, preferred_genres, genre_cols):
    """
    Compute genre_match score (0-1) between a movie and user's preferred genres.
    """
    if not preferred_genres:
        return 0.5  # neutral if no preference
    movie_genres = [g for g in genre_cols if movie_row.get(g, 0) == 1]
    if not movie_genres:
        return 0.0
    matches = len(set(movie_genres) & set(preferred_genres))
    score = matches / len(preferred_genres)
    return min(score, 1.0)


def get_dataset():
    """
    High-level function: download + load + compute features.
    Returns (df, genre_cols).
    """
    path = download_movielens()
    movies = load_movies(path)
    ratings = load_ratings(path)
    df, genre_cols = compute_movie_features(movies, ratings)
    return df, genre_cols

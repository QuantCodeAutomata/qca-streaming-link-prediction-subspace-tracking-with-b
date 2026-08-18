"""
Loader for MovieLens-latest-small dataset (streaming recommendation experiment).

Downloads ml-latest-small from GroupLens if not already present, extracts
ratings.csv, maps userId/movieId to contiguous 0-based indices, sorts events
chronologically (random tie-breaking with fixed seed), and returns the first
max_updates events as a list of (movie_idx, user_idx, rating) tuples.

Used as a realistic proxy for MovieLens 32M: same data format, smaller scale
suitable for feasibility experiments with rank r=200.

Source: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
"""

from __future__ import annotations
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


ML_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ML_SMALL_ZIP = "ml-latest-small.zip"
ML_SMALL_DIR = "ml-latest-small"


def _download_if_missing(data_dir: Path, url: str, filename: str) -> Path:
    dest = data_dir / filename
    if dest.exists():
        return dest
    print(f"[movielens_loader] Downloading {url} …")
    urllib.request.urlretrieve(url, dest)
    print(f"[movielens_loader] Saved to {dest}")
    return dest


def _extract_if_missing(data_dir: Path, zip_path: Path, subdir: str) -> Path:
    extracted = data_dir / subdir
    if extracted.exists():
        return extracted
    print(f"[movielens_loader] Extracting {zip_path} …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    print(f"[movielens_loader] Extracted to {extracted}")
    return extracted


def load_movielens(
    data_dir: str | Path,
    max_updates: int = 2000,
    random_seed: int = 42,
) -> Tuple[List[Tuple[int, int, float]], int, int]:
    """
    Load MovieLens-latest-small ratings, sort chronologically, return first
    max_updates events as a streaming sequence.

    Downloads ml-latest-small.zip from GroupLens on first call.

    Parameters
    ----------
    data_dir    : directory where raw data is stored / downloaded
    max_updates : number of chronological rating events to return
    random_seed : seed for random tie-breaking among equal timestamps

    Returns
    -------
    stream : list of (movie_idx, user_idx, rating) tuples in chronological order,
             length = min(max_updates, total_ratings)
    m      : number of unique movies  (rows of the implicit rating matrix)
    n      : number of unique users   (columns of the implicit rating matrix)
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    zip_path = _download_if_missing(data_dir, ML_SMALL_URL, ML_SMALL_ZIP)
    extracted_dir = _extract_if_missing(data_dir, zip_path, ML_SMALL_DIR)

    ratings_path = extracted_dir / "ratings.csv"
    df = pd.read_csv(ratings_path, dtype={"userId": int, "movieId": int,
                                           "rating": float, "timestamp": int})

    # Random tie-breaking: add a small jitter column derived from seed
    rng = np.random.default_rng(random_seed)
    df["_jitter"] = rng.random(len(df))
    df = df.sort_values(["timestamp", "_jitter"]).reset_index(drop=True)
    df = df.drop(columns=["_jitter"])

    # Map IDs to contiguous 0-based indices using the full dataset so that
    # m and n reflect the complete rating matrix dimensions.
    unique_movies = np.sort(df["movieId"].unique())
    unique_users = np.sort(df["userId"].unique())
    movie_map = {mid: idx for idx, mid in enumerate(unique_movies)}
    user_map = {uid: idx for idx, uid in enumerate(unique_users)}

    m = len(unique_movies)
    n = len(unique_users)

    df_head = df.head(max_updates)
    stream: List[Tuple[int, int, float]] = [
        (movie_map[row.movieId], user_map[row.userId], float(row.rating))
        for row in df_head.itertuples(index=False)
    ]

    print(
        f"[movielens_loader] Loaded {len(stream)} events "
        f"(m={m} movies, n={n} users, from {len(df)} total ratings)"
    )
    return stream, m, n

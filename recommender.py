"""Core recommendation engine.

This module reproduces the pipeline from ``notebooks/movie_recommendation_system.ipynb``:

1. ``data/movies.pkl`` holds one ``tags`` string per movie (overview + genres +
   keywords + top-3 cast + director), created in the notebook.
2. Tags are vectorised with ``CountVectorizer(max_features=5000, stop_words='english')``.
3. Pairwise ``cosine_similarity`` gives the movie-to-movie similarity matrix.
4. ``recommend`` returns the most similar movies for a given title.

The similarity matrix is rebuilt on start-up instead of being shipped as a
~185 MB pickle (GitHub's file limit is 100 MB). The result is identical.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent / "data"
MOVIES_PKL = DATA_DIR / "movies.pkl"
TMDB_CSV = DATA_DIR / "tmdb_5000_movies.csv"

MAX_FEATURES = 5000


@dataclass(frozen=True)
class Recommendation:
    """A single recommended movie."""

    rank: int
    movie_id: int
    title: str
    score: float  # cosine similarity, 0..1


def load_movies() -> pd.DataFrame:
    """Load the preprocessed movies (``movie_id``, ``title``, ``tags``).

    The index is reset so that row labels equal row positions. In the notebook
    ``dropna`` leaves gaps in the index, which would make label-based lookups
    into the similarity matrix point at the wrong row.
    """
    return pd.read_pickle(MOVIES_PKL).reset_index(drop=True)


def build_similarity(movies: pd.DataFrame) -> np.ndarray:
    """Vectorise the tags and compute the cosine-similarity matrix."""
    cv = CountVectorizer(max_features=MAX_FEATURES, stop_words="english")
    vector = cv.fit_transform(movies["tags"])
    return cosine_similarity(vector)


def load_metadata() -> dict[int, dict]:
    """Display-only metadata (year, rating, genres, overview) keyed by TMDB id.

    This is used purely for presentation; it plays no part in the similarity.
    """
    cols = ["id", "genres", "overview", "release_date", "vote_average", "runtime"]
    df = pd.read_csv(TMDB_CSV, usecols=cols)
    meta: dict[int, dict] = {}
    for row in df.itertuples(index=False):
        try:
            genres = [g["name"] for g in json.loads(row.genres)]
        except (TypeError, ValueError):
            genres = []
        year = str(row.release_date)[:4] if isinstance(row.release_date, str) else ""
        meta[int(row.id)] = {
            "genres": genres,
            "overview": row.overview if isinstance(row.overview, str) else "",
            "year": year,
            "rating": float(row.vote_average) if row.vote_average else 0.0,
            "runtime": int(row.runtime) if row.runtime == row.runtime and row.runtime else 0,
        }
    return meta


def recommend(
    title: str,
    movies: pd.DataFrame,
    similarity: np.ndarray,
    n: int = 10,
) -> list[Recommendation]:
    """Return the ``n`` movies most similar to ``title`` (excluding itself)."""
    matches = movies.index[movies["title"] == title]
    if len(matches) == 0:
        raise KeyError(f"Movie not found: {title!r}")
    index = int(matches[0])
    distances = sorted(
        list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1]
    )
    results = []
    for rank, (i, score) in enumerate(distances[1 : n + 1], start=1):
        row = movies.iloc[i]
        results.append(
            Recommendation(
                rank=rank,
                movie_id=int(row["movie_id"]),
                title=row["title"],
                score=float(score),
            )
        )
    return results

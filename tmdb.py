"""Optional poster lookup via the TMDB API.

Posters are purely cosmetic. Without an API key the app still works and shows
styled placeholders instead. Provide a free key (https://www.themoviedb.org/settings/api)
through the ``TMDB_API_KEY`` environment variable or ``.streamlit/secrets.toml``.
"""

from __future__ import annotations

import os

import requests

API_URL = "https://api.themoviedb.org/3/movie/{movie_id}"
IMAGE_URL = "https://image.tmdb.org/t/p/w342{path}"


def fetch_poster_url(movie_id: int, api_key: str) -> str | None:
    """Return the poster URL for a TMDB movie id, or ``None`` if unavailable."""
    if not api_key:
        return None
    try:
        resp = requests.get(
            API_URL.format(movie_id=movie_id),
            params={"api_key": api_key},
            timeout=5,
        )
        resp.raise_for_status()
        path = resp.json().get("poster_path")
    except (requests.RequestException, ValueError):
        return None
    return IMAGE_URL.format(path=path) if path else None


def env_api_key() -> str:
    return os.environ.get("TMDB_API_KEY", "")

"""Streamlit front-end for the Movie Recommendation System.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import streamlit as st

from recommender import (
    Recommendation,
    build_similarity,
    load_metadata,
    load_movies,
    recommend,
)
from tmdb import env_api_key, fetch_poster_url

ASSETS = Path(__file__).resolve().parent / "assets"

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Building the similarity matrix (one-time, a few seconds)...")
def load_engine():
    movies = load_movies()
    similarity = build_similarity(movies)
    return movies, similarity


@st.cache_data(show_spinner=False)
def load_meta():
    return load_metadata()


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def poster_for(movie_id: int, api_key: str) -> str | None:
    return fetch_poster_url(movie_id, api_key)


def get_api_key() -> str:
    try:
        key = st.secrets.get("TMDB_API_KEY", "")
    except Exception:  # no secrets.toml present
        key = ""
    return key or env_api_key()


# --------------------------------------------------------------------------- #
# HTML helpers
# --------------------------------------------------------------------------- #
def placeholder(title: str) -> str:
    """Gradient tile with initials, used when no poster is available."""
    hue = sum(ord(c) for c in title) * 7 % 360
    words = [w for w in title.replace(":", " ").split() if w[0].isalnum()]
    initials = "".join(w[0] for w in words[:2]).upper() or "?"
    return (
        f'<div class="ph" style="background:linear-gradient(135deg,'
        f'hsl({hue},55%,28%),hsl({(hue + 40) % 360},60%,16%))">{html.escape(initials)}</div>'
    )


def poster_html(title: str, url: str | None) -> str:
    if url:
        return f'<img src="{html.escape(url)}" alt="{html.escape(title)} poster" loading="lazy">'
    return placeholder(title)


def meta_line(m: dict) -> str:
    parts = []
    if m.get("year"):
        parts.append(html.escape(m["year"]))
    if m.get("rating"):
        parts.append(f'<b>&#9733; {m["rating"]:.1f}</b>')
    if m.get("runtime"):
        parts.append(f'{m["runtime"]} min')
    return " &nbsp;·&nbsp; ".join(parts)


def chips_html(genres: list[str], limit: int = 3) -> str:
    return "".join(f'<span class="chip">{html.escape(g)}</span>' for g in genres[:limit])


def card_html(rec: Recommendation, meta: dict, poster: str | None) -> str:
    m = meta.get(rec.movie_id, {})
    overview = html.escape(m.get("overview", "") or "No overview available.")
    return (
        '<div class="card">'
        f'<div class="poster">{poster_html(rec.title, poster)}'
        f'<span class="rank">#{rec.rank}</span>'
        f'<span class="match">{rec.score * 100:.0f}% similar</span></div>'
        f'<div class="overlay"><p>{overview}</p></div>'
        '<div class="info">'
        f'<div class="ctitle">{html.escape(rec.title)}</div>'
        f'<div class="cmeta">{meta_line(m)}</div>'
        f'<div class="chips">{chips_html(m.get("genres", []))}</div>'
        "</div></div>"
    )


def selected_html(title: str, movie_id: int, meta: dict, poster: str | None) -> str:
    m = meta.get(movie_id, {})
    return (
        '<div class="selected">'
        f'<div class="sposter">{poster_html(title, poster)}</div>'
        "<div>"
        '<div class="label">BECAUSE YOU PICKED</div>'
        f"<h2>{html.escape(title)}</h2>"
        f'<div class="smeta">{meta_line(m)}</div>'
        f'<div class="chips" style="margin-bottom:.7rem">{chips_html(m.get("genres", []), 5)}</div>'
        f'<div class="sover">{html.escape(m.get("overview", ""))}</div>'
        "</div></div>"
    )


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
def on_recommend():
    if st.session_state.get("movie"):
        st.session_state["active"] = st.session_state["movie"]


def on_surprise(titles: list[str]):
    choice = random.choice(titles)
    st.session_state["movie"] = choice
    st.session_state["active"] = choice


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.markdown(f"<style>{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

movies, similarity = load_engine()
meta = load_meta()
api_key = get_api_key()
titles = sorted(movies["title"].unique())

# ---- Sidebar ----
with st.sidebar:
    st.markdown("### Settings")
    top_n = st.slider("Number of recommendations", 5, 20, 10, help="How many similar movies to show.")
    st.markdown(
        f'<div class="stat-row"><div class="stat"><b>{len(titles):,}</b><span>Movies</span></div>'
        '<div class="stat"><b>5,000</b><span>Features</span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("### How it works")
    st.markdown(
        "This is a **content-based** recommender. Each movie is described by its "
        "overview, genres, keywords, top 3 cast and director. These are turned into "
        "word-count vectors (`CountVectorizer`) and compared with **cosine similarity**."
    )
    st.markdown("### Tech stack")
    st.markdown("Python · Pandas · NumPy · Scikit-learn · Streamlit")
    if not api_key:
        st.caption("Posters are off. Set `TMDB_API_KEY` to enable them (see README).")

# ---- Hero ----
st.markdown(
    '<div class="hero"><span class="eyebrow">CONTENT-BASED FILTERING &nbsp;·&nbsp; TMDB 5000</span>'
    "<h1>Find your next <span class='accent'>favourite movie</span></h1>"
    "<p>Pick a film you love and get ten that share its story, genres, cast and director. "
    "No ratings or watch history needed.</p></div>",
    unsafe_allow_html=True,
)

# ---- Controls ----
c1, c2, c3 = st.columns([5, 1.6, 1.6], vertical_alignment="bottom")
with c1:
    st.selectbox(
        "Choose a movie",
        titles,
        index=None,
        placeholder="Search for a movie, e.g. Avatar, Inception, The Dark Knight...",
        key="movie",
    )
with c2:
    st.button("Recommend", type="primary", on_click=on_recommend, disabled=not st.session_state.get("movie"))
with c3:
    st.button("Surprise me", on_click=on_surprise, args=(titles,))

# ---- Results ----
active = st.session_state.get("active")
if active:
    try:
        recs = recommend(active, movies, similarity, n=top_n)
    except KeyError:
        st.error("Sorry, that movie isn't in the dataset.")
        st.stop()

    row = movies[movies["title"] == active].iloc[0]
    selected_id = int(row["movie_id"])

    ids = [selected_id] + [r.movie_id for r in recs]
    if api_key:
        with st.spinner("Fetching posters..."), ThreadPoolExecutor(max_workers=8) as pool:
            posters = dict(zip(ids, pool.map(lambda i: poster_for(i, api_key), ids)))
    else:
        posters = {}

    st.markdown(selected_html(active, selected_id, meta, posters.get(selected_id)), unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-title">Recommended for you <small>{len(recs)} similar movies</small></div>',
        unsafe_allow_html=True,
    )
    cards = "".join(card_html(r, meta, posters.get(r.movie_id)) for r in recs)
    st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="section-title">How recommendations are made</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="steps">'
        '<div class="step"><div class="num">1</div><h4>Describe every movie</h4>'
        "<p>Overview, genres, keywords, top cast and director are merged into one text “tag” per film.</p></div>"
        '<div class="step"><div class="num">2</div><h4>Turn text into vectors</h4>'
        "<p>A bag-of-words model counts the 5,000 most informative terms for each movie.</p></div>"
        '<div class="step"><div class="num">3</div><h4>Find the closest films</h4>'
        "<p>Cosine similarity ranks every other movie against your pick and returns the best matches.</p></div>"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer">Built with Python, Scikit-learn and Streamlit · Data: TMDB 5000 Movies Dataset</div>',
    unsafe_allow_html=True,
)

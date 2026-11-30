# 🎬 Movie Recommendation System

A **content-based movie recommender** built with Python, Scikit-learn and Streamlit. Pick a movie you like and the app suggests similar ones by comparing their story, genres, keywords, cast and director. No user ratings or watch history needed.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Data-TMDB%205000-01B4E4)

<p align="center">
  <img src="assets/screenshot-home.png" alt="Home screen" width="48%">
  <img src="assets/screenshot-results.png" alt="Recommendations" width="48%">
</p>

## Overview

With thousands of titles across streaming platforms, choosing what to watch is hard. This project recommends movies purely from their **content**. Metadata is converted into numerical vectors with NLP techniques and compared using **cosine similarity**.

## Features

- Recommends the most similar movies for any title in the dataset (5, 10, up to 20 results)
- Modern dark UI with a searchable movie picker, **Surprise me** button and responsive card grid
- Each card shows rank, similarity score, year, rating, runtime and genres, with the overview on hover
- Optional movie posters via the TMDB API (falls back to styled placeholders without a key)
- Fast: the similarity matrix is built once at start-up and cached

## How it works

1. **Combine metadata:** overview, genres, keywords, top-3 cast and director become one `tags` string per movie.
2. **Vectorise:** `CountVectorizer(max_features=5000, stop_words='english')` turns each tag string into a bag-of-words vector.
3. **Compare:** `cosine_similarity` scores every movie against every other movie.
4. **Recommend:** the movies with the highest scores (excluding the selected one) are returned.

The full data-preparation workflow is documented in [`notebooks/movie_recommendation_system.ipynb`](notebooks/movie_recommendation_system.ipynb).

## Project structure

```
Movie-recommendation-system/
├── app.py                  # Streamlit user interface
├── recommender.py          # Recommendation engine (vectoriser, similarity, recommend)
├── tmdb.py                 # Optional poster lookup via the TMDB API
├── assets/
│   ├── style.css           # Custom UI styling
│   └── screenshot-*.png    # README screenshots
├── data/
│   ├── movies.pkl          # Preprocessed movies (id, title, tags)
│   └── tmdb_5000_movies.csv
├── notebooks/
│   └── movie_recommendation_system.ipynb
├── .streamlit/
│   ├── config.toml         # Dark theme
│   └── secrets.toml.example
└── requirements.txt
```

## Getting started

```bash
# 1. Clone and enter the project
git clone https://github.com/Manav920/Movie-recommendation-system.git
cd Movie-recommendation-system

# 2. (Recommended) create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens at <http://localhost:8501>. The first launch builds the similarity matrix, which takes a few seconds.

### Enable movie posters (optional)

1. Get a free API key from [TMDB](https://www.themoviedb.org/settings/api).
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key, or set the `TMDB_API_KEY` environment variable.

`secrets.toml` is git-ignored, so your key is never committed.

### Re-running the notebook

The notebook also needs `tmdb_5000_credits.csv`, which is not stored in this repo. Download the [TMDB Movie Metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) dataset and place the credits file in `data/`.

## Tech stack

Python · Pandas · NumPy · Scikit-learn (`CountVectorizer`, cosine similarity) · Streamlit · Pickle

## Dataset

[TMDB 5000 Movies Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata): movie titles, genres, cast, crew, keywords and overviews. The movies and credits files are merged on title before preprocessing.

## What I learned

- Data cleaning and preprocessing of nested JSON-like fields
- NLP feature engineering with a bag-of-words model
- Content-based recommendation with cosine similarity
- Model serialisation with Pickle
- Building and styling an interactive Streamlit application

## Acknowledgements

This product uses the TMDB API but is not endorsed or certified by TMDB.

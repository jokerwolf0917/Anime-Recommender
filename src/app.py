"""Interactive comparison of the shared ranking strategies."""
import time

import pandas as pd
import streamlit as st

try:
    from .app_helpers import merge_synopsis_robust
    from .collaborative_model import CFRecommender
    from .data_loader import DEFAULT_DATA_DIR, load_anime, load_ratings, load_synopsis
    from .ranking import Catalog, popularity_counts, prepare_catalog, prepare_ratings, rank_items
except ImportError:
    from app_helpers import merge_synopsis_robust
    from collaborative_model import CFRecommender
    from data_loader import DEFAULT_DATA_DIR, load_anime, load_ratings, load_synopsis
    from ranking import Catalog, popularity_counts, prepare_catalog, prepare_ratings, rank_items


LABELS = {
    "Hybrid": "hybrid",
    "Content-only": "content",
    "Collaborative filtering": "cf",
    "Popularity": "popular",
}


@st.cache_data(show_spinner=False)
def load_datasets(anime_path: str, synopsis_path: str, ratings_path: str):
    anime = load_anime(anime_path)
    ratings = load_ratings(ratings_path)
    try:
        synopsis = load_synopsis(synopsis_path)
    except FileNotFoundError:
        synopsis = None
    anime = prepare_catalog(merge_synopsis_robust(anime, synopsis))
    ratings = prepare_ratings(ratings, anime["MAL_ID"])
    return anime, ratings


@st.cache_resource(show_spinner=True)
def fit_content_model(anime: pd.DataFrame) -> Catalog:
    return Catalog.fit(anime)


@st.cache_resource(show_spinner=True)
def fit_cf_model(ratings: pd.DataFrame) -> CFRecommender:
    if ratings.empty:
        raise ValueError("No valid ratings are available for collaborative filtering.")
    cf = CFRecommender(k=40)
    cf.fit(ratings)
    return cf


@st.cache_data(show_spinner=False)
def sample_ratings_for_cf(ratings: pd.DataFrame, enabled: bool, sample_size: int):
    if enabled and 0 < sample_size < len(ratings):
        return ratings.sample(n=sample_size, random_state=42).sort_values(["user_id", "anime_id"])
    return ratings


@st.cache_data(show_spinner=False)
def observed_popularity(ratings: pd.DataFrame):
    return popularity_counts(ratings)


def toy_data():
    anime = pd.DataFrame({
        "MAL_ID": [1, 2, 3, 4, 5],
        "Name": ["A", "B", "C", "D", "E"],
        "Genres": ["Action, Adventure", "Romance", "Action, Sci-Fi", "Slice of Life", "Comedy"],
        "Type": ["TV", "TV", "Movie", "TV", "TV"],
        "Episodes": [12, 12, 1, 24, 12],
        "Score": [8.1, 7.9, 8.3, 7.0, 7.4],
        "Members": [100000, 85000, 120000, 50000, 60000],
        "synopsis": [
            "A hero fights monsters to save the city.",
            "Two students fall in love at school.",
            "A space battle between fleets.",
            "Daily life of a small town.",
            "A group of friends in funny situations.",
        ],
    })
    ratings = pd.DataFrame({
        "user_id": [10, 10, 10, 20, 20],
        "anime_id": [1, 2, 5, 2, 3],
        "rating": [9, 8, 7, 8, 9],
    })
    return prepare_catalog(anime), prepare_ratings(ratings, anime["MAL_ID"])


def show_error(message: str, exc: Exception):
    st.error(message)
    with st.expander("Technical details"):
        st.exception(exc)


st.set_page_config(page_title="Anime Recommender | Ranking lab", layout="wide")
st.title("Anime Recommender")
st.caption("Explore four ranking approaches, inspect why each result was ranked, and compare known-user and cold-start recommendations.")

with st.sidebar:
    st.header("Configuration")
    anime_path = st.text_input("anime.csv path", value=str(DEFAULT_DATA_DIR / "anime.csv"))
    synopsis_path = st.text_input("anime_with_synopsis.csv path (optional)",
                                  value=str(DEFAULT_DATA_DIR / "anime_with_synopsis.csv"))
    ratings_path = st.text_input("rating_complete.csv path", value=str(DEFAULT_DATA_DIR / "rating_complete.csv"))
    label = st.radio("Mode", list(LABELS), index=0)
    mode = LABELS[label]
    like_threshold = st.slider("Like threshold (rating ≥)", 1, 10, 7)
    top_n = st.slider("Top-N", 1, 20, 10)
    candidate_size = st.slider("CF candidate size (M)", 50, 500, 200, step=50,
                               help="Hybrid first retrieves M estimated ratings, then reranks by content similarity.")
    fast_cf = st.checkbox("Fast demo CF training (sample ratings)", value=True)
    cf_sample_size = st.number_input("CF sample size (rows)", min_value=10000, value=200000, step=10000)
    build_btn = st.button("Build Indexes / Fit Models", type="primary")
    st.caption("Content features exclude catalogue rating and popularity aggregates. "
               "Popularity uses observed raters in the interaction data.")

is_toy = False
try:
    anime, ratings = load_datasets(anime_path, synopsis_path, ratings_path)
except FileNotFoundError:
    is_toy = True
    anime, ratings = toy_data()
except Exception as exc:
    is_toy = True
    show_error("Could not load or prepare the CSVs; using synthetic demo instead.", exc)
    anime, ratings = toy_data()

if is_toy:
    st.info("Toy demo mode: five fictional titles and two synthetic user histories. "
            "All four approaches run on this fixture; scores are not a real-world benchmark.")

user_ids = ratings["user_id"].unique()
default_uid = int(user_ids.min()) if len(user_ids) else 1
user_id = int(st.number_input("User ID (toy)" if is_toy else "User ID", value=default_uid, min_value=1, step=1))
history = ratings.loc[ratings["user_id"] == user_id]
count_seen = history["anime_id"].nunique()
count_liked = history.loc[history["rating"] >= like_threshold, "anime_id"].nunique()
cols = st.columns(3)
cols[0].metric("Rated titles", int(count_seen))
cols[1].metric("Liked titles", int(count_liked))
cols[2].metric("Unseen candidates", len(anime) - int(count_seen))
if not count_seen:
    st.warning("No rating history for this user. Popularity works without history; CF may use its global-mean fallback.")
elif not count_liked:
    st.info("No ratings meet the like threshold; content falls back to observed popularity, hybrid to CF.")

cf_train = sample_ratings_for_cf(ratings, fast_cf, int(cf_sample_size)) if mode in {"cf", "hybrid"} else None
if cf_train is not None:
    st.caption(f"CF training: {len(cf_train):,} of {len(ratings):,} valid unique rating pairs. "
               "User history and candidate exclusion use all loaded observations.")

if build_btn:
    try:
        if mode in {"content", "hybrid"}:
            fit_content_model(anime)
        if cf_train is not None:
            fit_cf_model(cf_train)
        st.success("Indexes and selected models are ready.")
    except Exception as exc:
        show_error("Model training failed.", exc)

if st.button("Recommend (toy)" if is_toy else "Recommend Top-N", type="primary"):
    try:
        start = time.perf_counter()
        catalogue = fit_content_model(anime) if mode in {"content", "hybrid"} else Catalog.metadata_only(anime)
        cf = fit_cf_model(cf_train) if cf_train is not None else None
        result = rank_items(
            user_id, history, catalogue, observed_popularity(ratings), mode=mode,
            cf_model=cf, top_n=top_n, candidate_size=candidate_size, like_threshold=like_threshold,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        st.subheader(f"Top-{top_n} Recommendations")
        st.caption(f"Strategy: {result.strategy} | Elapsed including model lookup/training: {elapsed_ms:.1f} ms")
        if result.strategy != mode:
            st.info(f"{label} fell back to {result.strategy} because no usable liked-item profile was available.")
        if result.recommendations.empty:
            st.info("No unseen titles remain in the loaded catalogue.")
        else:
            display_cols = [c for c in [
                "Rank", "MAL_ID", "Name", "Type", "Episodes", "Genres",
                "CF estimate (1–10)", "CF retrieval rank", "Content cosine", "Observed raters", "Reason",
            ] if c in result.recommendations]
            st.dataframe(result.recommendations[display_cols], use_container_width=True, hide_index=True)
            with st.expander("How to read the scores"):
                st.markdown(
                    "- **CF estimate:** estimated 1–10 rating, not an observed user rating. "
                    "Unsupported predictions may use the fitted global mean.\n"
                    "- **CF retrieval rank:** position among unseen candidates before hybrid re-ranking.\n"
                    "- **Content cosine:** normalized similarity to the liked-item profile (larger is closer), "
                    "not a probability.\n"
                    "- **Observed raters:** distinct users who rated an item in the loaded interactions; "
                    "never the catalogue Members field.\n"
                    "- Every strategy excludes rated titles and breaks score ties by item ID."
                )
    except Exception as exc:
        show_error("Failed to generate recommendations.", exc)

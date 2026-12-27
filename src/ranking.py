"""Shared ranking pipeline for Streamlit serving and offline evaluation.

Metadata features deliberately exclude rating/popularity aggregates (Score,
Members, Favorites): those may contain held-out interactions. Catalogue text
and episode counts are the only item features. Every ranker receives the same
eligible catalogue and training-only user history.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from .app_helpers import build_numeric_features, combine_item_text
    from .content_model import ContentRecommender
    from .data_loader import clean_text
except ImportError:
    from app_helpers import build_numeric_features, combine_item_text
    from content_model import ContentRecommender
    from data_loader import clean_text


MODES = ("popular", "content", "cf", "hybrid")


def prepare_catalog(anime: pd.DataFrame) -> pd.DataFrame:
    """Stable catalogue order and one row per positive, integral item ID."""
    if "MAL_ID" not in anime:
        raise ValueError("Anime data must contain MAL_ID")
    result = anime.copy()
    ids = pd.to_numeric(result["MAL_ID"], errors="coerce")
    valid = ids.notna() & np.isfinite(ids) & (ids > 0) & (ids % 1 == 0)
    result = result.loc[valid].copy()
    result["MAL_ID"] = ids[valid].astype("int64")
    result = result.drop_duplicates("MAL_ID").sort_values("MAL_ID").reset_index(drop=True)
    if result.empty:
        raise ValueError("Catalogue has no valid item IDs")
    return result


def prepare_ratings(ratings: pd.DataFrame, item_ids) -> pd.DataFrame:
    """Consolidate duplicate user-item pairs before splitting; discard invalid rows."""
    cols = ["user_id", "anime_id", "rating"]
    if not set(cols).issubset(ratings.columns):
        raise ValueError("Ratings must contain user_id, anime_id, rating")
    safe = ratings[cols].apply(pd.to_numeric, errors="coerce")
    for col in ("user_id", "anime_id"):
        safe = safe.loc[safe[col].notna() & np.isfinite(safe[col]) & (safe[col] > 0)
                        & (safe[col] % 1 == 0)]
    safe = safe.loc[safe["rating"].between(1, 10) & safe["anime_id"].isin(item_ids)].copy()
    safe[["user_id", "anime_id"]] = safe[["user_id", "anime_id"]].astype("int64")
    # Average repeated ratings because this dataset has no event timestamps.
    return safe.groupby(["user_id", "anime_id"], as_index=False, sort=True)["rating"].mean()


@dataclass
class Catalog:
    items: pd.DataFrame
    item_matrix: np.ndarray
    id2idx: dict[int, int]

    @classmethod
    def metadata_only(cls, anime: pd.DataFrame) -> "Catalog":
        """Avoid TF-IDF/SVD entirely for strategies that do not need content."""
        items = prepare_catalog(anime)
        return cls(items, np.empty((len(items), 0)), {int(aid): i for i, aid in enumerate(items["MAL_ID"])})

    @classmethod
    def fit(cls, anime: pd.DataFrame) -> "Catalog":
        items = prepare_catalog(anime)
        texts = items.apply(lambda row: combine_item_text(row, clean_text), axis=1)
        # Numeric aggregates derived from community ratings are unsafe for the
        # offline holdout. Episodes are structural metadata, not interactions.
        numeric = build_numeric_features(items[["Episodes"]] if "Episodes" in items else items[[]])
        content = ContentRecommender(n_components=200)
        content.fit(texts, numeric)
        matrix = content.item_matrix.astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        return cls(items, matrix, {int(aid): i for i, aid in enumerate(items["MAL_ID"])})


def popularity_counts(train: pd.DataFrame) -> dict[int, int]:
    """Unique raters per item, not a full-dataset catalogue aggregate."""
    return train.groupby("anime_id")["user_id"].nunique().to_dict()


def user_profile(history: pd.DataFrame, catalog: Catalog, threshold: float) -> np.ndarray:
    liked = history.loc[history["rating"] >= threshold]
    known = liked.loc[liked["anime_id"].isin(catalog.id2idx)]
    if known.empty:
        return np.zeros(catalog.item_matrix.shape[1], dtype=float)
    indices = [catalog.id2idx[aid] for aid in known["anime_id"]]
    weights = known["rating"].to_numpy(dtype=float)
    weights = weights - weights.min() + 1
    vector = np.average(catalog.item_matrix[indices], axis=0, weights=weights)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


@dataclass
class RankResult:
    recommendations: pd.DataFrame
    strategy: str


def rank_items(
    user_id: int,
    history: pd.DataFrame,
    catalog: Catalog,
    popularity: dict[int, int],
    *,
    mode: str,
    cf_model=None,
    top_n: int = 10,
    candidate_size: int = 200,
    like_threshold: float = 7,
) -> RankResult:
    """Rank unseen items; score columns describe the *actual* strategy.

    All modes receive all unseen catalogue items. Hybrid retrieves the top M
    CF estimates, then re-ranks just that shortlist by content cosine. Ranking
    ties use ascending MAL_ID (not dataframe ordering or hash ordering).
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if top_n < 1 or (mode == "hybrid" and candidate_size < top_n):
        raise ValueError("top_n must be positive and hybrid candidate_size >= top_n")
    if not 1 <= like_threshold <= 10:
        raise ValueError("like_threshold must be in [1, 10]")
    if mode in {"cf", "hybrid"} and cf_model is None:
        raise ValueError("CF and hybrid require a fitted CF model")

    seen = set(history["anime_id"])
    candidates = [int(aid) for aid in catalog.items["MAL_ID"] if aid not in seen]
    if not candidates:
        return RankResult(catalog.items.iloc[:0].copy(), mode)

    profile = user_profile(history, catalog, like_threshold) if mode in {"content", "hybrid"} else None
    has_profile = profile is not None and bool(np.linalg.norm(profile))
    strategy = mode
    if mode == "content" and not has_profile:
        strategy = "popular"
    elif mode == "hybrid" and not has_profile:
        strategy = "cf"

    cf_scores: dict[int, float] = {}
    retrieval_rank: dict[int, int] = {}
    content_scores: dict[int, float] = {}
    if strategy in {"cf", "hybrid"}:
        cf_scores = {aid: float(cf_model.predict(user_id, aid)) for aid in candidates}
        candidates.sort(key=lambda aid: (-cf_scores[aid], aid))
        retrieval_rank = {aid: index + 1 for index, aid in enumerate(candidates)}
        if strategy == "hybrid":
            candidates = candidates[:candidate_size]
    if strategy in {"content", "hybrid"}:
        # Both item and user vectors are normalized in the same feature space.
        similarities = catalog.item_matrix @ profile
        content_scores = {aid: float(similarities[catalog.id2idx[aid]]) for aid in candidates}
        candidates.sort(key=lambda aid: (-content_scores[aid], aid))
    elif strategy == "popular":
        candidates.sort(key=lambda aid: (-popularity.get(aid, 0), aid))

    ids = candidates[:top_n]
    recs = catalog.items.iloc[[catalog.id2idx[aid] for aid in ids]].copy()
    recs.insert(0, "Rank", range(1, len(ids) + 1))
    if strategy in {"cf", "hybrid"}:
        recs["CF estimate (1–10)"] = [cf_scores[aid] for aid in ids]
        recs["CF retrieval rank"] = [retrieval_rank[aid] for aid in ids]
    if strategy in {"content", "hybrid"}:
        recs["Content cosine"] = [content_scores[aid] for aid in ids]
    if strategy == "popular":
        recs["Observed raters"] = [popularity.get(aid, 0) for aid in ids]
    reason = {
        "popular": "Ranked by observed rater count",
        "content": "Ranked by similarity to liked items",
        "cf": "Ranked by estimated rating (may use global mean fallback)",
        "hybrid": "CF shortlist, re-ranked by similarity to liked items",
    }[strategy]
    recs["Reason"] = reason
    return RankResult(recs.reset_index(drop=True), strategy)

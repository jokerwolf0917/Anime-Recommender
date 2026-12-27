"""Reproducible ranking evaluation: python -m src.evaluation --demo.

This is a random warm-start holdout, not temporal prediction or cold-start
evaluation. Static catalogue metadata may be known for all catalogue items;
rating-derived item aggregates are excluded. Only the training interactions
can populate CF, popularity, user profiles and seen sets.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .app_helpers import merge_synopsis_robust
    from .collaborative_model import CFRecommender
    from .ranking import MODES, Catalog, popularity_counts, prepare_ratings, rank_items
except ImportError:
    from app_helpers import merge_synopsis_robust
    from collaborative_model import CFRecommender
    from ranking import MODES, Catalog, popularity_counts, prepare_ratings, rank_items


def precision_at_n(recommended, relevant, n=10):
    return len(set(recommended[:n]) & set(relevant)) / n


def recall_at_n(recommended, relevant, n=10):
    relevant = set(relevant)
    return len(set(recommended[:n]) & relevant) / len(relevant) if relevant else 0


def hit_ratio_at_n(recommended, relevant, n=10):
    return float(bool(set(recommended[:n]) & set(relevant)))


def ndcg_at_n(recommended, relevant, n=10):
    relevant = set(relevant)
    seen = set()
    dcg = 0.0
    for i, item in enumerate(recommended[:n]):
        if item in relevant and item not in seen:
            dcg += 1.0 / np.log2(i + 2)
        seen.add(item)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), n)))
    return dcg / idcg if idcg > 0 else 0


def warm_start_split(
    interactions: pd.DataFrame,
    *,
    seed: int = 42,
    test_fraction: float = 0.25,
    like_threshold: float = 7,
    min_train: int = 2,
    max_users: int | None = 100,
):
    """Hold out positive ratings from selected warm-start users.

    Input must already have one row per user/item and valid catalogue IDs.
    Each selected user keeps >= min_train interactions AND >= 1 positive
    rating in train. Only evaluated users are split; others are train-only.
    Sorting beforehand ensures the result is invariant to CSV row order.
    """
    if not 0 < test_fraction < 1 or min_train < 1 or not 1 <= like_threshold <= 10:
        raise ValueError("Invalid holdout configuration")
    if max_users is not None and max_users < 1:
        raise ValueError("max_users must be positive or None")
    if interactions.duplicated(["user_id", "anime_id"]).any():
        raise ValueError("Deduplicate user-item pairs before splitting")

    ordered = interactions.sort_values(["user_id", "anime_id"]).reset_index(drop=True)
    positive = ordered.loc[ordered["rating"] >= like_threshold]
    total = ordered.groupby("user_id").size()
    counts = positive.groupby("user_id").size()
    eligible = sorted(int(uid) for uid, count in counts.items()
                      if count >= 2 and total[uid] > min_train)
    rng = np.random.default_rng(seed)
    selected = eligible
    if max_users is not None and len(eligible) > max_users:
        selected = sorted(int(uid) for uid in rng.choice(eligible, size=max_users, replace=False))
    if not selected:
        raise ValueError("No eligible warm-start users (need >=2 positive ratings and enough train interactions).")
    held_indices = []
    # Filter/group only the selected positive rows; do not rescan per user.
    held_groups = positive.loc[positive["user_id"].isin(selected)].groupby("user_id")
    for uid, rows in held_groups:
        n = min(max(1, math.floor(len(rows) * test_fraction)), len(rows) - 1,
                int(total[uid]) - min_train)
        held_indices.extend(rng.choice(rows.index.to_numpy(), size=n, replace=False).tolist())
    mask = ordered.index.isin(held_indices)
    return ordered.loc[~mask].reset_index(drop=True), ordered.loc[mask].reset_index(drop=True), len(eligible)


def evaluate(
    anime: pd.DataFrame,
    ratings: pd.DataFrame,
    *,
    seed: int = 42,
    top_n: int = 10,
    candidate_size: int = 200,
    like_threshold: float = 7,
    test_fraction: float = 0.25,
    min_train: int = 2,
    max_users: int | None = 100,
):
    if top_n < 1 or candidate_size < top_n:
        raise ValueError("Require 1 <= top_n <= candidate_size")
    catalogue = Catalog.fit(anime)
    interactions = prepare_ratings(ratings, catalogue.id2idx)
    train, heldout, eligible = warm_start_split(
        interactions, seed=seed, test_fraction=test_fraction,
        like_threshold=like_threshold, min_train=min_train, max_users=max_users,
    )
    cf = CFRecommender()
    cf.fit(train)
    popularity = popularity_counts(train)
    all_ids = set(catalogue.id2idx)
    test_users = set(heldout["user_id"])
    train_histories = dict(tuple(train.loc[train["user_id"].isin(test_users)].groupby("user_id")))
    relevant_by_user = heldout.groupby("user_id")["anime_id"].agg(set).to_dict()

    scores = {mode: [] for mode in MODES}
    unique = {mode: set() for mode in MODES}
    recommended_counts = {mode: 0 for mode in MODES}
    fallback_users = {mode: 0 for mode in MODES}
    eligible_union = set()
    for uid in sorted(test_users):
        history = train_histories[uid]
        seen = set(history["anime_id"])
        relevant = relevant_by_user[uid]
        candidates = all_ids - seen
        if not relevant or not relevant <= candidates:
            raise AssertionError("Held-out relevance must be unseen and eligible")
        eligible_union.update(candidates)
        for mode in MODES:
            result = rank_items(uid, history, catalogue, popularity, mode=mode, cf_model=cf,
                                top_n=top_n, candidate_size=candidate_size,
                                like_threshold=like_threshold)
            ids = result.recommendations["MAL_ID"].tolist()
            if len(ids) != len(set(ids)) or not set(ids) <= candidates:
                raise AssertionError(f"{mode} returned duplicate or ineligible items")
            fallback_users[mode] += result.strategy != mode
            unique[mode].update(ids)
            recommended_counts[mode] += len(ids)
            scores[mode].append([
                precision_at_n(ids, relevant, top_n), recall_at_n(ids, relevant, top_n),
                hit_ratio_at_n(ids, relevant, top_n), ndcg_at_n(ids, relevant, top_n),
            ])

    results = {}
    for mode, values in scores.items():
        means = np.mean(values, axis=0)
        results[mode] = dict(zip(("precision", "recall", "hit_rate", "ndcg"), map(float, means)))
        results[mode].update({
            "catalog_coverage": len(unique[mode]) / len(all_ids),
            "eligible_union_coverage": len(unique[mode]) / len(eligible_union),
            "unique_items_recommended": len(unique[mode]),
            "mean_recommendations": recommended_counts[mode] / len(test_users),
            "fallback_users": fallback_users[mode],
        })

    return {
        "protocol": "seeded random per-user warm-start positive holdout",
        "parameters": {"seed": seed, "top_n": top_n, "candidate_size": candidate_size,
                       "like_threshold": like_threshold, "test_fraction": test_fraction,
                       "min_train": min_train, "max_users": max_users},
        "counts": {"catalog_items": len(all_ids), "input_rating_rows": len(ratings),
                   "valid_unique_interactions": len(interactions), "train_interactions": len(train),
                   "heldout_positive_interactions": len(heldout), "eligible_users": eligible,
                   "evaluated_users": len(test_users), "eligible_union_items": len(eligible_union)},
        "metrics_at_k": results,
        "limitations": [
            "Random positive holdout, not chronological, not cold-start user prediction.",
            "Static catalogue metadata is assumed available; Score, Members and Favorites are excluded.",
            "Every model uses identical eligible candidates (all catalogue IDs minus training history), "
            "relevance, seed and evaluated users; only hybrid internally shortlists candidates.",
            "Precision denominator is K, even if fewer than K items are eligible. Metrics are macro user averages.",
            "No hyperparameter tuning or cross-validation is performed; use separate validation folds before tuning.",
        ],
    }


def synthetic_demo():
    """Small, clearly labelled artificial dataset with overlapping tastes."""
    genres = ["Action", "Action", "Action", "Romance", "Romance", "Romance",
              "Sci-Fi", "Sci-Fi", "Sci-Fi", "Comedy", "Comedy", "Comedy"]
    anime = pd.DataFrame({"MAL_ID": range(1, 13), "Name": [f"Synthetic title {x}" for x in range(1, 13)],
                          "Genres": genres, "Episodes": [12] * 12})
    rows = []
    for uid in range(1, 13):
        base = 3 * ((uid - 1) // 3)
        for aid in range(base + 1, base + 4):
            rows.append((uid, aid, 8 + uid % 2))
        rows.extend([(uid, ((base + 3) % 12) + 1, 5), (uid, ((base + 6) % 12) + 1, 4)])
    return anime, pd.DataFrame(rows, columns=["user_id", "anime_id", "rating"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Evaluate only the built-in synthetic fixture")
    parser.add_argument("--anime", type=Path, help="Local catalogue CSV")
    parser.add_argument("--ratings", type=Path, help="Local ratings CSV")
    parser.add_argument("--synopsis", type=Path, help="Optional local synopsis CSV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--candidate-size", type=int, default=200)
    parser.add_argument("--like-threshold", type=float, default=7)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--min-train", type=int, default=2)
    parser.add_argument("--max-users", type=int, default=100, help="Number of evaluated users; 0 means all")
    parser.add_argument("--ratings-limit", type=int, help="Read first N rows for a bounded smoke benchmark (not representative)")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args(argv)
    if args.demo:
        if args.anime or args.ratings or args.synopsis or args.ratings_limit is not None:
            parser.error("--demo must not be combined with local file options")
        anime, ratings = synthetic_demo()
        source = "synthetic fixture"
    else:
        if not (args.anime and args.ratings):
            parser.error("Supply --demo or both --anime and --ratings")
        if args.ratings_limit is not None and args.ratings_limit < 1:
            parser.error("--ratings-limit must be positive")
        anime = pd.read_csv(args.anime)
        if args.synopsis:
            anime = merge_synopsis_robust(anime, pd.read_csv(args.synopsis))
        ratings = pd.read_csv(args.ratings, usecols=["user_id", "anime_id", "rating"], nrows=args.ratings_limit)
        source = "local CSV first-N rows (smoke; non-representative)" if args.ratings_limit else "local CSV"
    try:
        report = evaluate(anime, ratings, seed=args.seed, top_n=args.top_n,
                          candidate_size=args.candidate_size, like_threshold=args.like_threshold,
                          test_fraction=args.test_fraction, min_train=args.min_train,
                          max_users=args.max_users or None)
    except ValueError as exc:
        parser.error(str(exc))
    report["source"] = source
    report["parameters"]["ratings_limit"] = args.ratings_limit
    document = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(document + "\n", encoding="utf-8")
    print(document)


if __name__ == "__main__":
    main()

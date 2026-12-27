import json
import subprocess
import sys

import pandas as pd
import pytest

from src import evaluation
from src.ranking import prepare_ratings


def test_split_is_deterministic_disjoint_and_warm_start():
    anime, raw = evaluation.synthetic_demo()
    ratings = prepare_ratings(raw, anime.MAL_ID)
    train, test, eligible = evaluation.warm_start_split(ratings, max_users=5, seed=17)
    t2, h2, _ = evaluation.warm_start_split(ratings.sample(frac=1, random_state=3), max_users=5, seed=17)
    pd.testing.assert_frame_equal(train, t2)
    pd.testing.assert_frame_equal(test, h2)
    assert eligible == 12 and test.user_id.nunique() == 5
    assert len(train) + len(test) == len(ratings)
    assert not set(zip(train.user_id, train.anime_id)) & set(zip(test.user_id, test.anime_id))
    for user, group in test.groupby("user_id"):
        history = train[train.user_id == user]
        assert len(history) >= 2 and (history.rating >= 7).any()
        assert (group.rating >= 7).all()


def test_benchmark_fits_train_only_and_passes_same_train_history_to_all_models(monkeypatch):
    anime, raw = evaluation.synthetic_demo()
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    prepared = prepare_ratings(raw, anime.MAL_ID)
    expected_train, test, _ = evaluation.warm_start_split(prepared, seed=19, max_users=4)
    relevant = test.groupby("user_id")["anime_id"].agg(set).to_dict()
    real_fit = evaluation.CFRecommender.fit
    real_rank = evaluation.rank_items
    observed = {}

    def inspect_fit(self, ratings):
        pd.testing.assert_frame_equal(ratings, expected_train)
        return real_fit(self, ratings)

    def inspect_rank(uid, history, catalogue, popularity, **kwargs):
        expected_history = expected_train[expected_train.user_id == uid]
        pd.testing.assert_frame_equal(history, expected_history)
        assert not relevant[uid] & set(history.anime_id)
        assert popularity == expected_train.groupby("anime_id")["user_id"].nunique().to_dict()
        observed.setdefault(uid, set()).add(kwargs["mode"])
        return real_rank(uid, history, catalogue, popularity, **kwargs)

    monkeypatch.setattr(evaluation.CFRecommender, "fit", inspect_fit)
    monkeypatch.setattr(evaluation, "rank_items", inspect_rank)
    result = evaluation.evaluate(anime, raw, seed=19, max_users=4, top_n=3, candidate_size=6)
    assert result["counts"]["valid_unique_interactions"] == 60
    assert result["counts"]["evaluated_users"] == 4
    assert all(modes == {"popular", "content", "cf", "hybrid"} for modes in observed.values())
    for values in result["metrics_at_k"].values():
        for key in ("precision", "recall", "hit_rate", "ndcg", "catalog_coverage", "eligible_union_coverage"):
            assert 0 <= values[key] <= 1


def test_duplicate_ndcg_credit_is_not_counted_twice():
    assert evaluation.ndcg_at_n([1, 1], {1}, 2) == 1.0


def test_evaluator_refuses_no_eligible_users():
    anime, raw = evaluation.synthetic_demo()
    with pytest.raises(ValueError, match="No eligible"):
        evaluation.evaluate(anime, raw[raw.rating < 7])


def test_cli_report_is_valid_json_and_reproducible(tmp_path):
    args = [sys.executable, "-m", "src.evaluation", "--demo", "--top-n", "3",
            "--candidate-size", "6", "--max-users", "4", "--seed", "13"]
    out = tmp_path / "report.json"
    first = subprocess.run(args + ["--output", str(out)], capture_output=True, text=True, check=True)
    second = subprocess.run(args, capture_output=True, text=True, check=True)
    report = json.loads(first.stdout)
    assert report == json.loads(out.read_text()) == json.loads(second.stdout)
    assert report["source"] == "synthetic fixture"
    assert report["counts"]["evaluated_users"] == 4
    assert report["parameters"]["seed"] == 13


def test_local_csv_cli_labels_bounded_input(tmp_path):
    anime, ratings = evaluation.synthetic_demo()
    anime_file = tmp_path / "anime.csv"
    ratings_file = tmp_path / "ratings.csv"
    anime.to_csv(anime_file, index=False)
    ratings.to_csv(ratings_file, index=False)
    args = [sys.executable, "-m", "src.evaluation", "--anime", str(anime_file),
            "--ratings", str(ratings_file), "--ratings-limit", "30",
            "--top-n", "3", "--candidate-size", "6"]
    run = subprocess.run(args, capture_output=True, text=True, check=True)
    report = json.loads(run.stdout)
    assert report["source"] == "local CSV first-N rows (smoke; non-representative)"
    assert report["counts"]["input_rating_rows"] == 30
    assert report["parameters"]["ratings_limit"] == 30

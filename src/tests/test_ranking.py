import numpy as np
import pandas as pd
import pytest

from src.ranking import Catalog, MODES, popularity_counts, prepare_ratings, rank_items


class FixedCF:
    def predict(self, user_id, item_id):
        return {2: 9.7, 3: 8.5, 4: 2.0, 5: 8.0}[item_id]


def fixture():
    items = pd.DataFrame({"MAL_ID": [1, 2, 3, 4, 5]})
    matrix = np.array([[1., 0.], [0., 1.], [.8, .6], [1., 0.], [0., 1.]])
    catalog = Catalog(items, matrix, {aid: i for i, aid in enumerate(items.MAL_ID)})
    history = pd.DataFrame({"user_id": [10], "anime_id": [1], "rating": [9]})
    popularity = {1: 99, 2: 2, 3: 1, 4: 4, 5: 3}
    return catalog, history, popularity


@pytest.mark.parametrize("mode", MODES)
def test_all_modes_exclude_seen_and_never_duplicate(mode):
    catalog, history, popularity = fixture()
    result = rank_items(10, history, catalog, popularity, mode=mode,
                        cf_model=FixedCF(), top_n=3, candidate_size=4)
    ids = result.recommendations["MAL_ID"].tolist()
    assert len(ids) == len(set(ids)) == 3
    assert 1 not in ids
    assert result.recommendations["Rank"].tolist() == [1, 2, 3]


def test_hybrid_retrieves_then_reranks_only_shortlist():
    catalog, history, popularity = fixture()
    result = rank_items(10, history, catalog, popularity, mode="hybrid",
                        cf_model=FixedCF(), top_n=2, candidate_size=2)
    assert result.recommendations["MAL_ID"].tolist() == [3, 2]
    assert result.recommendations["CF retrieval rank"].tolist() == [2, 1]
    assert result.recommendations["CF estimate (1–10)"].tolist() == [8.5, 9.7]
    np.testing.assert_allclose(result.recommendations["Content cosine"], [.8, 0])


def test_empty_liked_profile_falls_back_without_misleading_labels():
    catalog, history, popularity = fixture()
    content = rank_items(10, history, catalog, popularity, mode="content", top_n=2, like_threshold=10)
    hybrid = rank_items(10, history, catalog, popularity, mode="hybrid",
                        cf_model=FixedCF(), top_n=2, candidate_size=3, like_threshold=10)
    assert content.strategy == "popular"
    assert content.recommendations["MAL_ID"].tolist() == [4, 5]
    assert "Content cosine" not in content.recommendations
    assert hybrid.strategy == "cf"
    assert hybrid.recommendations["MAL_ID"].tolist() == [2, 3]
    assert "Content cosine" not in hybrid.recommendations


def test_catalogue_rating_aggregates_do_not_affect_features():
    base = pd.DataFrame({
        "MAL_ID": [1, 2, 3], "Name": ["A", "B", "C"], "Genres": ["Action", "Comedy", "Drama"],
        "Episodes": [12, 24, 6], "Score": [1, 3, 9], "Members": [1, 9, 100], "Favorites": [1, 2, 3],
    })
    changed = base.assign(Score=[9, 8, 1], Members=[100000, 1, 5], Favorites=[500, 3, 50])
    np.testing.assert_allclose(Catalog.fit(base).item_matrix, Catalog.fit(changed).item_matrix)


def test_rating_consolidation_filters_invalid_catalogue_and_duplicate_pairs():
    raw = pd.DataFrame({
        "user_id": [1, 1, 1, 1, 1, 0, 1.5], "anime_id": [2, 2, 4, 3, 3, 2, 2],
        "rating": [8, 10, 9, 0, 11, 9, 9],
    })
    clean = prepare_ratings(raw, [1, 2, 3])
    assert clean.to_dict("records") == [{"user_id": 1, "anime_id": 2, "rating": 9.0}]
    assert popularity_counts(clean) == {2: 1}


def test_cf_and_popularity_do_not_need_content_features():
    catalog, history, popularity = fixture()
    metadata = Catalog.metadata_only(catalog.items)
    assert metadata.item_matrix.shape == (5, 0)
    cf = rank_items(10, history, metadata, popularity, mode="cf", cf_model=FixedCF(), top_n=2)
    pop = rank_items(10, history, metadata, popularity, mode="popular", top_n=2)
    assert cf.recommendations["MAL_ID"].tolist() == [2, 3]
    assert pop.recommendations["MAL_ID"].tolist() == [4, 5]

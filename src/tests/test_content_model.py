import numpy as np

from src.content_model import ContentRecommender


def test_fits_five_item_toy_corpus_with_default_components():
    texts = [
        "A hero fights monsters to save the city.",
        "Two students fall in love at school.",
        "A space battle between fleets.",
        "Daily life of a small town.",
        "A group of friends in funny situations.",
    ]
    numeric = np.arange(15, dtype=float).reshape(5, 3)
    model = ContentRecommender(n_components=200)

    model.fit(texts, numeric)

    assert model.item_matrix.shape[0] == 5
    assert model.item_matrix.shape[1] <= 5 + numeric.shape[1]
    assert np.isfinite(model.item_matrix).all()
    assert len(model.recommend(model.item_matrix[0], top_n=3)) == 3


def test_relaxes_document_frequency_if_all_terms_are_pruned():
    texts = [f"unique{i}" for i in range(10)]
    model = ContentRecommender(n_components=200)
    model.fit(texts, np.arange(10).reshape(10, 1))

    assert model.vectorizer.min_df == 1
    assert model.item_matrix.shape[0] == 10
    assert np.isfinite(model.item_matrix).all()


def test_single_text_feature_does_not_require_svd():
    model = ContentRecommender()
    model.fit(["action", "action"], np.array([[1.0], [2.0]]))

    assert model.svd is None
    assert model.item_matrix.shape == (2, 2)
    assert np.isfinite(model.item_matrix).all()


def test_blank_text_falls_back_to_scaled_numeric_features():
    model = ContentRecommender()
    model.fit(["", ""], np.array([[10.0], [20.0]]))

    assert model.vectorizer is None
    np.testing.assert_allclose(model.item_matrix, [[0.0], [1.0]])


def test_one_item_with_multiple_words_can_be_fitted():
    model = ContentRecommender()
    model.fit(["space battle"], np.array([[1.0]]))

    assert model.item_matrix.shape == (1, 2)
    assert np.isfinite(model.item_matrix).all()

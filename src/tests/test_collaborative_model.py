import pandas as pd

from src.collaborative_model import CFRecommender


def test_fit_uses_all_supplied_training_ratings():
    ratings = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3],
        "anime_id": [10, 11, 10, 11, 12],
        "rating": [8, 9, 7, 6, 10],
    })
    model = CFRecommender()
    model.fit(ratings)

    assert model.algo.trainset.n_ratings == len(ratings)
    assert model.algo.trainset.to_inner_uid(3) is not None

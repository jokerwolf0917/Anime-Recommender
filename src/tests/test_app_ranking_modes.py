import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import data_loader
from src.evaluation import synthetic_demo


@pytest.mark.parametrize("label,score", [
    ("Hybrid", "Content cosine"), ("Content-only", "Content cosine"),
    ("Collaborative filtering", "CF estimate (1–10)"), ("Popularity", "Observed raters"),
])
def test_real_csv_ui_modes_show_scores_and_exclude_history(tmp_path, monkeypatch, label, score):
    anime, ratings = synthetic_demo()
    anime.to_csv(tmp_path / "anime.csv", index=False)
    ratings.to_csv(tmp_path / "rating_complete.csv", index=False)
    monkeypatch.setattr(data_loader, "DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "data_loader", data_loader)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value(label)
    app.run(timeout=30)
    next(button for button in app.button if button.label == "Recommend Top-N").click().run(timeout=30)
    assert not app.exception and not app.error
    assert len(app.dataframe) == 1
    recs = app.dataframe[0].value
    seen = set(ratings.loc[ratings.user_id == 1, "anime_id"])
    assert len(recs) == len(set(recs.MAL_ID))
    assert not set(recs.MAL_ID) & seen
    assert score in recs
    if label == "Hybrid":
        assert "CF retrieval rank" in recs
        assert all(recs["Content cosine"].iloc[i] >= recs["Content cosine"].iloc[i+1]
                   for i in range(len(recs)-1))


def test_toy_unknown_user_reports_cold_start_and_popularity(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "data_loader", data_loader)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio[0].set_value("Content-only")
    next(n for n in app.number_input if n.label == "User ID (toy)").set_value(999)
    app.run(timeout=30)
    next(button for button in app.button if button.label == "Recommend (toy)").click().run(timeout=30)
    assert not app.exception and not app.error
    assert "Observed raters" in app.dataframe[0].value
    assert any("fell back to popular" in info.value for info in app.info)

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import data_loader


def test_toy_demo_recommends_only_unseen_anime(tmp_path, monkeypatch):
    # Force missing data files even when a developer has installed Kaggle data.
    monkeypatch.setattr(data_loader, "DEFAULT_DATA_DIR", tmp_path)
    # Streamlit also supports running app.py as a script, using top-level imports.
    monkeypatch.setitem(sys.modules, "data_loader", data_loader)

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert not app.error
    assert any("Toy demo mode" in element.value for element in app.info)

    next(button for button in app.button if button.label == "Recommend (toy)").click().run(timeout=30)

    assert not app.exception
    assert len(app.dataframe) == 1
    assert set(app.dataframe[0].value["MAL_ID"]) == {3, 4}

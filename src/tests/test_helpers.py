import pandas as pd

def test_merge_synopsis_preserves_base_and_deduplicates_external_items():
    from src.app_helpers import merge_synopsis_robust
    base = pd.DataFrame({"MAL_ID": [1, 2], "synopsis": ["base one", "base two"], "Genres": ["A", "B"]})
    external = pd.DataFrame({"MAL_ID": [1, 1], "sypnopsis": ["Unknown", "new one"], "Genres": ["", "C"]})
    merged = merge_synopsis_robust(base, external)
    assert merged["MAL_ID"].tolist() == [1, 2]
    assert merged["synopsis"].tolist() == ["new one", "base two"]
    assert merged["Genres"].tolist() == ["C", "B"]

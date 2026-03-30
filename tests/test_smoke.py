from dinerobola.data_loader import load_dataset
from dinerobola.preprocessing import preprocess_dataset


def test_dataset_loads():
    df = load_dataset()
    assert len(df) > 0


def test_preprocessing_runs():
    df = load_dataset()
    data = preprocess_dataset(df)
    assert "player_name" in data.columns
    assert "text_variant_a" in data.columns
    assert "text_variant_b" in data.columns
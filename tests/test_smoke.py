from pathlib import Path

from src.features import FEATURE_COLUMNS, engineer_features
from src.generate_synthetic_data import generate_portfolio
from src.recommend_actions import recommend_actions


def test_synthetic_pipeline_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "synthetic"
    generate_portfolio(data_dir, n_projects=8, seed=7)
    frame = engineer_features(data_dir)

    assert len(frame) > 0
    assert set(FEATURE_COLUMNS).issubset(frame.columns)
    assert frame["project_id"].nunique() == 8
    driver, action = recommend_actions(frame.iloc[-1])
    assert driver
    assert action.endswith(".")

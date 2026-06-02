"""Run the public PMO analytics demo end to end."""

from pathlib import Path

from src.generate_synthetic_data import generate_portfolio
from src.train_model import train_models


def main() -> None:
    data_dir = Path("data/synthetic")
    generate_portfolio(data_dir, n_projects=180, seed=42)
    metrics = train_models(data_dir, Path("artifacts"), Path("figures"))
    print("Pipeline complete.")
    print(metrics)


if __name__ == "__main__":
    main()

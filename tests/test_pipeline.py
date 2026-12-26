from pathlib import Path
from src.train import run_pipeline


def test_house_price_voting_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    models = {m["model"]: m for m in results["models"]}
    assert models["Voting_Weighted"]["r2"] >= 0.94
    assert models["Voting_Weighted"]["rmse"] < models["Ridge"]["rmse"]

    for fname in [
        "metrics.json",
        "model_comparison.csv",
        "voting_model_comparison.png",
        "voting_diagnostics.png",
    ]:
        assert (project_root / "outputs" / fname).exists()

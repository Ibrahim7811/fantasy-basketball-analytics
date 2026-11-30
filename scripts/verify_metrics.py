"""Recalculate the committed test metrics from committed predictions; no API calls."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Rolling average (5)", "Linear Regression", "Random Forest", "PyTorch")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "experiments/final_test_predictions.csv")
    parser.add_argument("--metrics", type=Path, default=ROOT / "experiments/final_test_metrics.csv")
    args = parser.parse_args(argv)
    with args.predictions.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Prediction report is empty")
    with args.metrics.open(newline="", encoding="utf-8") as handle:
        expected = {row["model"]: row for row in csv.DictReader(handle)}
    calculated = {}
    for model in MODELS:
        errors = []
        for row in rows:
            actual, prediction = float(row["FANTASY_POINTS"]), float(row[model])
            if not math.isfinite(actual) or not math.isfinite(prediction):
                raise ValueError(f"Non-finite value in {model} report")
            errors.append(abs(actual - prediction))
        calculated[model] = math.fsum(errors) / len(errors)
    baseline = calculated["Rolling average (5)"]
    for model, mae in sorted(calculated.items(), key=lambda item: item[1]):
        saved = expected[model]
        improvement = 100 * (baseline - mae) / baseline
        if int(saved["test_rows"]) != len(rows):
            raise ValueError(f"Test-row count differs for {model}")
        if not math.isclose(mae, float(saved["test_mae"]), rel_tol=0, abs_tol=1e-5):
            raise ValueError(f"MAE differs for {model}")
        if not math.isclose(improvement, float(saved["improvement_over_baseline_pct"]), rel_tol=0, abs_tol=1e-4):
            raise ValueError(f"Baseline comparison differs for {model}")
        print(f"{model}: MAE {mae:.4f}; baseline improvement {improvement:+.2f}% — VERIFIED")
    print(f"All saved metrics reproduced from {len(rows)} test predictions.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

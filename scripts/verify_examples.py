"""Validate the documented request examples against the actual API schemas."""
import json
from pathlib import Path
from fantasy_basketball.schemas import PredictionRequest, DailyLineupRequest, WeeklyLineupRequest, MatchupRequest

ROOT = Path(__file__).resolve().parents[1]

def main() -> int:
    examples = {
        "predict.json": PredictionRequest,
        "daily_lineup.json": DailyLineupRequest,
        "weekly_lineup.json": WeeklyLineupRequest,
        "matchup.json": MatchupRequest,
    }
    for filename, schema in examples.items():
        body = json.loads((ROOT / "examples" / filename).read_text(encoding="utf-8"))
        schema.model_validate(body)
        print(f"{filename}: {schema.__name__} — VERIFIED")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

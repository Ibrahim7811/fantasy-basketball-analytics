"""Check the public or local API against the documented historical demonstration."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_FP = {"linear_regression": 57.5782, "random_forest": 54.1965, "pytorch": 57.4699}
DATES = [f"2026-02-{day:02d}" for day in range(2, 9)]

def request_json(base_url: str, endpoint: str, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    request = Request(base_url + endpoint, data=body, headers={"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "fantasy-basketball-verification/1"})
    with urlopen(request, timeout=180) as response:
        if response.status != 200:
            raise ValueError(f"{endpoint}: HTTP {response.status}")
        return json.load(response)

def require_close(actual: float, expected: float, label: str) -> None:
    if not math.isfinite(actual) or not math.isfinite(expected) or not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-4):
        raise ValueError(f"{label}: {actual} does not match {expected}")

def verify_daily(day: dict, model: str, roster: list[dict]) -> None:
    if day["model"] != model or day["as_of_date"] != "2026-02-02":
        raise ValueError("Daily forecast model/cutoff differs from request")
    if set(day["lineup"]) != {"PG", "C1", "SG"}:
        raise ValueError("Response lineup slots differ from request")
    roster_by_id = {player["player_id"]: player for player in roster}
    seen = set()
    projections = []
    for slot, player in day["lineup"].items():
        if player is None:
            continue
        player_id = player["player_id"]
        if player_id in seen or player_id not in roster_by_id:
            raise ValueError("Lineup contains duplicate or unrequested players")
        seen.add(player_id)
        source = roster_by_id[player_id]
        if day["game_date"] not in source["schedule"] or player["name"] != source["name"]:
            raise ValueError("Lineup contains an off-day or misidentified player")
        required_position = "C" if slot == "C1" else slot
        if required_position not in player["positions"]:
            raise ValueError("Lineup contains an ineligible assignment")
        projections.append(player["projected_fp"])
    require_close(day["projected_total"], math.fsum(projections), "Daily total")

def verify_week(week: dict, model: str, roster: list[dict]) -> None:
    if week["model"] != model or week["as_of_date"] != "2026-02-02":
        raise ValueError("Weekly forecast model/cutoff differs from request")
    if [day["game_date"] for day in week["daily_results"]] != DATES:
        raise ValueError("Weekly forecast must contain all seven dates in order")
    for day in week["daily_results"]:
        verify_daily(day, model, roster)
    require_close(week["projected_total"], math.fsum(day["projected_total"] for day in week["daily_results"]), "Weekly total")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="https://fantasy-basketball-analytics.onrender.com")
    parser.add_argument("--output", type=Path, help="Optional JSON verification report")
    args = parser.parse_args(argv)
    base_url = args.base_url.rstrip("/")
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
        parser.error("--base-url must be an HTTP(S) service URL without credentials")
    fixtures = {name: json.loads((ROOT / "examples" / filename).read_text(encoding="utf-8")) for name, filename in {"predict": "predict.json", "daily": "daily_lineup.json", "weekly": "weekly_lineup.json", "matchup": "matchup.json"}.items()}
    health = None
    for attempt in range(3):
        try:
            health = request_json(base_url, "/health")
            break
        except (URLError, TimeoutError, ValueError):
            if attempt == 2:
                raise
            time.sleep(3)
    if health != {"status": "ok"}:
        raise ValueError("Health response differs from expected status")
    schema = request_json(base_url, "/openapi.json")
    if not {"/predict", "/lineups/daily", "/lineups/weekly", "/matchups"}.issubset(schema["paths"]):
        raise ValueError("Expected API routes are missing")
    checks = []
    for model, expected_fp in REFERENCE_FP.items():
        projection = request_json(base_url, "/predict", {**fixtures["predict"], "model": model})
        if projection["model"] != model or projection["player_id"] != 203999 or projection["as_of_date"] != "2026-02-03":
            raise ValueError("Prediction identity, model, or history cutoff differs")
        require_close(projection["projected_fp"], expected_fp, f"{model} prediction")
        daily = request_json(base_url, "/lineups/daily", {**fixtures["daily"], "model": model})
        if daily["game_date"] != "2026-02-03":
            raise ValueError("Daily forecast date differs from request")
        verify_daily(daily, model, fixtures["daily"]["players"])
        weekly = request_json(base_url, "/lineups/weekly", {**fixtures["weekly"], "model": model})
        verify_week(weekly, model, fixtures["weekly"]["players"])
        matchup = request_json(base_url, "/matchups", {**fixtures["matchup"], "model": model})
        if matchup["model"] != model or matchup["as_of_date"] != "2026-02-02":
            raise ValueError("Matchup model/cutoff differs from request")
        verify_week(matchup["team_a"], model, fixtures["matchup"]["team_a"])
        verify_week(matchup["team_b"], model, fixtures["matchup"]["team_b"])
        total_a, total_b = matchup["team_a"]["projected_total"], matchup["team_b"]["projected_total"]
        difference = total_a - total_b
        require_close(matchup["point_diff"], difference, "Matchup point difference")
        require_close(total_a + total_b, weekly["projected_total"], "Combined matchup and roster totals")
        winner = "Team A" if difference > 0 else "Team B" if difference < 0 else "Tie"
        if matchup["projected_winner"] != winner:
            raise ValueError("Matchup winner differs from team totals")
        check = {"model": model, "projected_fp": projection["projected_fp"], "weekly_total": weekly["projected_total"], "projected_winner": winner, "point_diff": difference, "checks_passed": 4}
        checks.append(check)
        print(f"{model}: prediction, daily lineup, weekly lineup, matchup — VERIFIED", flush=True)
    report = {"base_url": base_url, "verified_at_utc": datetime.now(timezone.utc).isoformat(), "inference_requests_passed": 12, "checks": checks}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report saved: {args.output}")
    print("All 12 inference requests passed, plus health and API-schema checks.")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)

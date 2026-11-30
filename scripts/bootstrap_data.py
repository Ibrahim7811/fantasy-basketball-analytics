"""Fetch the demonstration cohort into local SQLite using the tested ingestion functions."""
import argparse
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
import requests
from fantasy_basketball.database import get_connection, initialize_database
from fantasy_basketball.ingestion import sync_teams, sync_schedule, sync_player_game_logs

ROOT = Path(__file__).resolve().parents[1]

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite-path", type=Path, default=ROOT / "data/demo.db")
    parser.add_argument("--players", type=Path, default=ROOT / "examples/players_32.json")
    parser.add_argument("--seasons", nargs="+", default=["2024-25", "2025-26"])
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between player requests")
    args = parser.parse_args(argv)
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be a finite nonnegative number")
    players = json.loads(args.players.read_text(encoding="utf-8"))
    if not isinstance(players, list) or not players or any(not isinstance(name, str) or not name.strip() for name in players):
        parser.error("--players must contain a nonempty JSON list of player names")
    if len(players) != len(set(players)):
        parser.error("Player names must not be duplicated")
    args.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    connection = get_connection(str(args.sqlite_path))
    failures = []
    try:
        with connection:
            initialize_database(connection)
            team_lookup = sync_teams(connection)
        for season in args.seasons:
            with connection:
                games = sync_schedule(connection, season, team_lookup)
            print(f"{season}: {games} schedule games processed", flush=True)
            for player_name in players:
                try:
                    with connection:
                        count = sync_player_game_logs(connection, player_name, season, team_lookup)
                    print(f"  {player_name}: {count} game logs processed", flush=True)
                except (ValueError, sqlite3.Error, requests.exceptions.RequestException) as error:
                    failures.append((season, player_name))
                    print(f"  FAILED {player_name}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                time.sleep(args.delay)
        for table in ("teams", "players", "games", "player_game_stats"):
            count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"{table}: {count} rows")
    finally:
        connection.close()
    if failures:
        print(f"{len(failures)} player/season requests failed. Successful batches were retained; rerun to retry.", file=sys.stderr)
        return 1
    print(f"SQLite data ready: {args.sqlite_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

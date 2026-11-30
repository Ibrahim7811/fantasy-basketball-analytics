"""Populate an empty local Compose PostgreSQL database; never targets Neon."""
import argparse
import json
import os
from pathlib import Path
from dotenv import dotenv_values
from psycopg.conninfo import make_conninfo
from fantasy_basketball.database_setup import seed_postgres_from_sqlite

ROOT = Path(__file__).resolve().parents[1]

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite-path", type=Path, default=ROOT / "data/demo.db")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    args = parser.parse_args(argv)
    password = os.environ.get("POSTGRES_PASSWORD") or dotenv_values(args.env_file).get("POSTGRES_PASSWORD")
    if not password or password == "replace_with_your_local_password":
        parser.error("Set POSTGRES_PASSWORD in .env to your local PostgreSQL password")
    conninfo = make_conninfo(host="127.0.0.1", port=5433, dbname="fantasy_basketball", user="fantasy_app", password=password)
    counts = seed_postgres_from_sqlite(str(args.sqlite_path), conninfo)
    print("Local PostgreSQL setup completed:")
    print(json.dumps(counts, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

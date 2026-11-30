# Architecture and deployment

## Data preparation and training

1. `nba_data.py` retrieves schedules/game logs; `ingestion.py` validates matchups and writes SQLite upserts.
2. Teams and games are loaded before dependent player-game statistics. Game IDs remain text to preserve leading zeros.
3. `prepare_game_logs` sorts each player/season chronologically, applies scoring weights, shifts rolling fantasy/minutes statistics, and calculates rest days.
4. `build_training_dataset` assembles player/season frames. Experiments separate dates into training, validation, and a reserved test period.
5. Linear Regression and Random Forest fit the selected columns; PyTorch fits a training-only scaler and restores its best validation checkpoint.
6. Model bundles preserve feature order and scoring metadata. The release contains a size/checksum manifest.

## Serving path

```mermaid
flowchart TD
    Request["Validated API request"] --> Resource["Resolve model and database"]
    Resource --> History["Load player/season history"]
    History --> Cutoff["Keep dates before history cutoff"]
    Cutoff --> Features["Build next-game features"]
    Features --> Projection["Saved-model prediction"]
    Projection --> Single["Player response"]
    Projection --> Optimizer["Eligibility-aware lineup optimizer"]
    Optimizer --> Daily["Daily and weekly lineups"]
    Daily --> Matchup["Team totals and projected winner"]
```

The API creates a database connection for each request and closes it in a `finally` block. PostgreSQL uses `%s` parameter placeholders; SQLite uses `?`. Data values are supplied separately from SQL strings. The same inference logic consumes both loaders' canonical DataFrame columns.

Lineups are chosen by recursive search with a branch-and-bound upper bound, preventing duplicate player assignments while respecting schedules and positional eligibility. Weekly forecasts repeat the optimizer over the inclusive date range with one shared history cutoff. Matchups optimize both rosters independently, then compare totals.

## Hosting

| Component | Local development | Public demonstration |
|---|---|---|
| API | Docker Compose, `127.0.0.1:8001` | Render Docker web service |
| PostgreSQL | Compose service, host port `5433` | Neon managed PostgreSQL |
| Models | Installed into Docker image during build | Same pinned release installed at build |
| Historical data | SQLite plus local migration | Verified PostgreSQL snapshot |
| Liveness | `/health` | `/health` |

The web process listens on `0.0.0.0` and `${PORT:-8000}`. The image runs as `appuser`. Its installed model directory is readable without host bind mounts. No database password is embedded in the Dockerfile or release assets.

Public runtime variables:

```text
FANTASY_DATABASE_URL=<Neon connection string, including SSL parameters>
FANTASY_MODEL_DIR=/models
```

The local Compose file explicitly uses its own PostgreSQL service and passes its password through `PGPASSWORD`. Compose reads `.env` for interpolation. The FastAPI module reads process environment variables at import time; it does not automatically load `.env`.

## Database setup

`seed_postgres_from_sqlite` opens the source using SQLite URI read-only mode and starts a snapshot transaction. The migration creates the target schema if needed, refuses populated target tables, inserts parent records before foreign-key dependents, checks counts, and runs atomically on PostgreSQL. The setup CLI reads its destination from `FANTASY_DATABASE_URL`.

The local helper deliberately constructs a connection to `127.0.0.1:5433`; it does not consume a saved Neon URL. A repeated successful setup is rejected rather than replacing existing data.

## Validation evidence and limits

- All four tables' records were compared between local SQLite and the hosted PostgreSQL snapshot after reopening connections.
- Three saved-model predictions were checked against reference values in local, containerized, and public environments.
- Nine daily/weekly/matchup responses across all three models matched local reference responses with floating-point tolerances.
- A local container constrained to 512 MiB completed the demonstration requests without an OOM termination; observed memory was approximately 312–333 MiB in those checks. This is not a load test or a hosted peak-memory guarantee.
- GitHub Actions runs the test suite with a temporary PostgreSQL service, builds the image, starts it, and checks `/health`.
- `/health` returns process liveness only. Use the deployment verification script to exercise models and database reads.

## Experimental work

`explanations.py` contains unit-tested linear contribution calculations, structured contexts, and a configurable LLM client. The public API does not expose this functionality. No live provider integration, generated-output quality evaluation, or Yahoo OAuth/roster import is claimed for this version.

# Fantasy Basketball Analytics

Predict NBA fantasy points, optimize daily and weekly lineups, and compare head-to-head matchups through a deployed FastAPI service.

[Interactive API demo](https://fantasy-basketball-analytics.onrender.com/docs) · [Health](https://fantasy-basketball-analytics.onrender.com/health) · [Model release](https://github.com/Ibrahim7811/fantasy-basketball-analytics/releases/tag/models-v1) · [CI](https://github.com/Ibrahim7811/fantasy-basketball-analytics/actions)

The application combines NBA game-log ingestion, chronological feature engineering, scikit-learn and PyTorch models, eligibility-aware lineup optimization, and PostgreSQL-backed inference. Docker builds install a checksum-pinned release containing all three evaluated models. The public API runs on Render with its database on Neon.

**This is a historical-data demonstration.** Use the supplied 2025–26 examples to reproduce the demonstrated predictions. Player availability, injuries, fantasy-provider rosters, and current-season statistics are not updated automatically. A free hosting instance can take time to wake after inactivity.

## Features

- Ingest NBA teams, regular-season schedules, and player game logs into SQLite.
- Calculate fantasy points, shifted rolling averages, minutes features, and rest days.
- Compare Linear Regression, Random Forest, and a PyTorch neural network against a five-game rolling baseline.
- Use date-separated training, validation, and test sets; select the model on validation results.
- Load trusted saved models and project players using history strictly before a specified cutoff.
- Optimize eligible lineups for a day or week, preserving the original roster inputs.
- Compare two teams' optimized weekly totals and report a projected winner and point difference.
- Support SQLite and PostgreSQL reads, atomic migration into an empty PostgreSQL destination, and verified model packaging/installation.
- Validate API requests with Pydantic and run automated tests, PostgreSQL integration tests, and Docker build checks in GitHub Actions.
- Retain the original CSV-based command-line matchup simulator.

Yahoo integration and LLM-generated explanations are **future work**, not completed public features. The repository contains tested experimental explanation-context/client code, but the deployed API has no explanation endpoint and requires no LLM key.

## Model results

The evaluated dataset contains **4,118 player-game records for 32 players across 2024–25 and 2025–26**, with **4,054 usable feature rows** after preprocessing. Thirty teams and 2,460 schedule games are stored separately.

| Split | Dates | Rows |
|---|---|---:|
| Training | 2024-10-24 through 2025-11-23 | 2,639 |
| Validation | 2025-11-24 through 2026-01-30 | 730 |
| Reserved test | 2026-01-31 through 2026-04-12 | 685 |

The selected release uses `FP_AVG_5`, `FP_AVG_10`, and `REST_DAYS`. Five-feature alternatives that also included rolling minutes were evaluated on validation data; the three-feature Linear Regression model had the best validation MAE.

| Model | Validation MAE | Final test MAE | Test improvement over rolling baseline |
|---|---:|---:|---:|
| **Linear Regression — selected on validation** | **8.8247** | **9.0210** | **3.04%** |
| PyTorch | 8.8802 | 9.0371 | 2.87% |
| Rolling average, 5 games | 9.2929 | 9.3038 | 0.00% |
| Random Forest | 9.0761 | 9.6675 | -3.91% |

MAE measures average absolute error in fantasy points; it is not percentage accuracy or a guaranteed error bound. The small Linear Regression/PyTorch difference does not establish statistical superiority. Test metrics describe historical one-game-ahead predictions, **not separately measured weekly matchup accuracy**.

Recalculate the committed metrics directly from the committed predictions using only Python's standard library:

```bash
python3 -m scripts.verify_metrics
```

This verifies the saved evaluation arithmetic; it does not retrain the models. See [the model card](docs/MODEL_CARD.md) for training settings, scoring, and limitations.

## Try the public API

No local database, account, API key, or LLM subscription is needed to call the demonstration endpoints.

```bash
curl --fail https://fantasy-basketball-analytics.onrender.com/health
```

Predict Nikola Jokic's historical February 3, 2026 game:

```bash
curl --fail https://fantasy-basketball-analytics.onrender.com/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/predict.json
```

The reference Linear Regression projection is approximately **57.5782 FP**. Corresponding Random Forest and PyTorch projections are **54.1965** and **57.4699**. Floating-point differences across platforms are compared with tolerances.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Process liveness; does not prove database/model readiness |
| GET | `/docs` | Interactive OpenAPI documentation |
| GET | `/openapi.json` | Machine-readable API schema |
| POST | `/predict` | One player's next-game projection |
| POST | `/lineups/daily` | Eligible optimized daily lineup |
| POST | `/lineups/weekly` | Daily lineups and combined weekly projection |
| POST | `/matchups` | Two optimized teams, totals, projected winner, and difference |

Request examples are included for [prediction](examples/predict.json), [daily lineup](examples/daily_lineup.json), [weekly lineup](examples/weekly_lineup.json), and [matchup](examples/matchup.json). Their supplied rosters and schedules are demonstration inputs, not a live injury/availability feed.

```bash
curl --fail https://fantasy-basketball-analytics.onrender.com/lineups/daily \
  -H 'Content-Type: application/json' --data-binary @examples/daily_lineup.json
curl --fail https://fantasy-basketball-analytics.onrender.com/lineups/weekly \
  -H 'Content-Type: application/json' --data-binary @examples/weekly_lineup.json
curl --fail https://fantasy-basketball-analytics.onrender.com/matchups \
  -H 'Content-Type: application/json' --data-binary @examples/matchup.json
```

Models are selected with `linear_regression`, `random_forest`, or `pytorch`. `as_of_date` excludes **all games on or after that calendar date**. Weekly/matchup requests default to the start date and retain that cutoff across every forecast day. Scheduled rest-day adjustments assume participation in supplied intervening games.

Errors include `404` for missing stored players, `422` for invalid requests or insufficient prior history, and `503` for unavailable configured resources. A valid player ID alone does not guarantee that the selected season is stored.

Run the repeatable public deployment check, including all four inference endpoints for all three models:

```bash
python3 -m scripts.verify_deployment --output artifacts/deployment_verification.json
```

The script checks the three reference predictions, seven-day coverage, eligibility, player identity, duplicate assignments, daily/weekly sums, and matchup differences/winners. It issues 12 inference requests plus health/schema checks. Run it once when validating a deployment rather than using it as a polling service.

## Local setup from a fresh checkout

Use **Python 3.14** and Docker Desktop/Engine with Docker Compose. The release and dependencies are pinned to the versions in `requirements.txt`; serialized models should be used with that environment.

The implementation currently lives on `feature/nba-data`:

```bash
git clone --branch feature/nba-data https://github.com/Ibrahim7811/fantasy-basketball-analytics.git
cd fantasy-basketball-analytics
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Linux CPU-only installation can install Torch first from its CPU wheel index, as the Dockerfile and CI do:

```bash
python3 -m pip install 'torch==2.15.0' --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
```

Set `POSTGRES_PASSWORD` in `.env` to your chosen **local** password. Keep `.env` untracked. PostgreSQL's initial password is applied when its volume is first initialized; changing the variable later does not change an existing database role's password.

The Compose API uses local PostgreSQL, not your Neon account. Its model files come from the checksum-verified Docker image; no pre-existing local `models/` directory is needed.

### 1. Verify without fetching NBA data

```bash
python3 -m scripts.verify_examples
python3 -m scripts.verify_metrics
python3 -m pytest -q --tb=short
```

PostgreSQL integration tests intentionally skip unless configured. Start local PostgreSQL and include those tests with:

```bash
docker compose up -d --wait postgres
RUN_POSTGRES_TESTS=1 python3 -m pytest -q --tb=short -rs
```

The shared test fixture creates a unique test schema and removes it afterward. CI instead supplies `TEST_POSTGRES_URL` for its temporary database service. Unit tests do not require live NBA access, Neon credentials, or an LLM provider.

### 2. Fetch historical demonstration data

```bash
python3 -m scripts.bootstrap_data
```

This uses the existing ingestion functions and [the documented 32-player cohort](examples/players_32.json) to populate `data/demo.db` for both historical seasons. It performs network requests to the NBA stats service and can take several minutes. It commits schedules and player batches separately, reports failures, and supports rerunning through the existing upsert operations. A failed run exits nonzero; review its output before seeding PostgreSQL.

The hosted demonstration was verified against its original 4,118-row snapshot. A new NBA fetch can reflect upstream revisions, changed service availability, or corrections; exact row counts and reconstructed predictions are not guaranteed to remain identical. The frozen model release and committed test predictions remain the reference artifacts. No NBA requests occur during an API prediction.

### 3. Seed an empty local PostgreSQL database and start the API

```bash
docker compose up -d --wait postgres
python3 -m scripts.seed_local_database
docker compose up -d --build --wait api
```

The helper reads the local password from `.env`, opens SQLite read-only, and invokes the tested atomic migration. It refuses nonempty destination tables; it does not overwrite existing PostgreSQL data or target Neon.

If using an existing SQLite snapshot, pass its actual path:

```bash
python3 -m scripts.seed_local_database --sqlite-path data/fantasy_basketball.db
```

Open [local API docs](http://127.0.0.1:8001/docs). For the frozen reference data, run:

```bash
python3 -m scripts.verify_deployment --base-url http://127.0.0.1:8001
```

The reference prediction check can detect upstream data differences after a new fetch. The CLI's default public target uses the verified hosted snapshot.

Stop local services without deleting database volumes:

```bash
docker compose stop
```

Existing services using ports `8001` or `5433` must be stopped or remapped before starting a separate review checkout.

## Original CSV command-line mode

The original CS50P application accepts manually supplied projections and schedules. It does not use the trained models or require a populated database.

```bash
python3 project.py \
  --team-a Data/Samples/players.csv \
  --team-b Data/Samples/opponent.csv \
  --start 2026-11-09 \
  --end 2026-11-15 \
  --slots PG,SG,C1
```

CSV columns are `name,positions,projected_points,schedule,team`. Separate multiple positions or ISO schedule dates with semicolons. Omit `--slots` for `PG,SG,G,SF,PF,F,C1,C2,UTIL1,UTIL2`. The provided CSV values are manual examples, not validated historical player outcomes.

[Original CSV-mode video demo](https://youtu.be/defn-YKVqFQ).

## Architecture and project structure

```mermaid
flowchart TD
    NBA["NBA stats service"] --> Ingest["Ingestion and SQLite"]
    Ingest --> Features["Chronological feature engineering"]
    Features --> Training["Train and validate three models"]
    Training --> Release["Checksum-pinned model release"]
    Ingest --> Migration["Atomic PostgreSQL migration"]
    Migration --> Database["Hosted PostgreSQL on Neon"]
    Release --> Image["Docker image"]
    Image --> API["FastAPI on Render"]
    Database --> API
    API --> Results["Player projections, lineups, matchups"]
```

| Location | Responsibility |
|---|---|
| `fantasy_basketball/nba_data.py`, `ingestion.py` | NBA API retrieval and validated storage |
| `database.py`, `postgres_database.py`, `migration.py`, `database_setup.py` | Persistence and empty-target database setup |
| `data_processing.py`, `training_data.py` | Scoring, shifted features, chronological datasets/splits |
| `models.py`, `torch_model.py`, `training.py` | Model training, scaling, early stopping, and prediction |
| `model_persistence.py`, `artifacts.py` | Trusted model bundles, checksums, packaging, installation |
| `inference.py` | Date-cutoff predictions and projected daily/weekly optimization |
| `lineup.py`, `weekly.py`, `matchup.py`, `report.py` | Eligibility, optimization, comparison, formatting |
| `api.py`, `schemas.py` | FastAPI routes and Pydantic request/response validation |
| `explanations.py` | Experimental explanation support; not a public API feature |
| `project.py`, `Data/Samples/` | Original manual-projection CSV workflow |
| `Tests/`, `.github/workflows/ci.yml` | Automated tests, PostgreSQL CI service, Docker checks |
| `experiments/` | Frozen final test predictions and metrics |
| `scripts/`, `examples/`, `docs/` | Setup helpers, verification, API inputs, documentation |

See [architecture and deployment details](docs/ARCHITECTURE.md).

## Limitations and future improvements

- The 32-player cohort is a selected sample, not a league-wide or unseen-player evaluation.
- Current predictions use historical statistics and rest days; they omit live injuries, starting lineups, opponent strength, and role changes.
- Request schedules and positional eligibility are supplied by the caller. Yahoo imports, roster transactions, and automatic lineup submission are not implemented.
- The model release uses the scoring weights saved in model metadata. Changing the scoring system requires compatible retraining and evaluation; there is no per-request scoring-weight override.
- Weekly forecasts freeze completed history at the requested cutoff, while scheduled games affect rest-day assumptions. Individual-game MAE is not a measured weekly-win accuracy.
- Branch-and-bound lineup search is intended for ordinary fantasy rosters; unusually large rosters or long date ranges can be slow. The public demo is a single-worker, small-host service, not a throughput benchmark.
- Render/Neon free-tier sleeping and quota behavior can affect availability. `/health` is a liveness check; inference checks establish database/model readiness.
- LLM explanations and Yahoo integration remain future improvements. Experimental explanation unit tests do not establish live LLM quality, provider availability, or deployed functionality.

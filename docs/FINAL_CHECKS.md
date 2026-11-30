# Final release checklist

This checklist finalizes the deployed analyzer. Yahoo and live LLM explanations are excluded from the completed feature set.

## 1. Apply and review the finalization files

Extract the supplied finalization ZIP into the existing repository root. It replaces documentation, local Compose configuration, ignore/configuration templates, and CI configuration; it adds examples and scripts. It does not contain a private `.env`, credentials, databases, model binaries, or replacements for the prediction/optimizer implementation.

```bash
git status --short
git diff --stat
```

The Compose API now uses the model release installed in its image, so a clean checkout does not require a local model directory. Existing PostgreSQL volumes are retained. The scripts default to a separate `data/demo.db`; they do not modify the original `data/fantasy_basketball.db` unless you explicitly choose that path for ingestion.

## 2. Final checks in your working checkout

```bash
python3 -m scripts.verify_examples
python3 -m scripts.verify_metrics
docker compose up -d --wait postgres
RUN_POSTGRES_TESTS=1 python3 -m pytest -q --tb=short -rs
docker compose config --quiet
docker compose up -d --build --wait api
python3 -m scripts.verify_deployment --output artifacts/deployment_verification.json
python3 -m Benchmarks.benchmark_lineup
```

The public verification script defaults to the Render deployment. To verify your populated local Compose API as well:

```bash
python3 -m scripts.verify_deployment --base-url http://127.0.0.1:8001 --output artifacts/local_verification.json
```

Expected: documented examples validate, the four saved MAEs reproduce from 685 rows, PostgreSQL tests run rather than skip, and all 12 public inference requests pass. Keep benchmark output as a measurement for your machine; do not invent a published latency claim.

## 3. Commit and verify CI

Review unrelated untracked files such as local model folders, recordings, or exploratory experiments separately. Do not stage them merely to make `git status` clean.

```bash
git add README.md compose.yaml .env.example .gitignore .dockerignore .github/workflows/ci.yml docs/ examples/ scripts/
git diff --cached --stat
git commit -m "Finalize documentation, examples, and reproducible demo setup"
git push
```

Confirm the latest GitHub Actions run passes, including the new examples/metrics step, PostgreSQL integration, Docker build, and container liveness check.

## 4. Verify a separate fresh checkout

Stop the original checkout's local Compose services first if they use ports `8001` or `5433`. `docker compose stop` preserves its data volumes. Do not delete the existing volume to perform a review.

Clone into a **different directory**, so the review does not use your original environment or untracked data:

```bash
git clone --branch feature/nba-data https://github.com/Ibrahim7811/fantasy-basketball-analytics.git fantasy-basketball-review
cd fantasy-basketball-review
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Set a local `POSTGRES_PASSWORD` in the new `.env`. Then follow the README's checks, CSV command, data bootstrap, and empty-target PostgreSQL setup. The new checkout's Compose project name gives it a separate volume from the original checkout.

At minimum, verify a clean dependency install, the full test suite with PostgreSQL enabled, the original CSV CLI, saved-metric reproduction, and the public verification script. For a complete local model-backed setup, also run NBA bootstrap → local migration → Compose API. Record an NBA access failure as an external-data limitation rather than claiming that local data setup succeeded.

## 5. Make the finished code visible on the default branch

The repository's default branch is `main`; development and Render currently use `feature/nba-data`.

After the checks above pass, open and review a pull request from `feature/nba-data` into `main`. Merge the reviewed change when ready to publish the final project. In Render, change the linked branch to `main` and redeploy, then run the public verification command again. Do not delete the feature branch while Render still depends on it.

You can then remove the `--branch feature/nba-data` instruction from the README's clone command and describe `main` as the finished version. Keep the `models-v1` model tag and asset URLs unchanged.

## 6. Completion

The project can be described as complete when the final changes are committed, the latest CI run is green, documented setup has been checked in the separate checkout, and the public endpoints have been verified after the final deployment. Yahoo imports and live LLM explanations remain clearly labeled future work.

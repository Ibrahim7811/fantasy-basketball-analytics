# Model card: models-v1

## Intended use

Historical fantasy-point projections and demonstrations of daily lineup and head-to-head planning. This release supports exploratory fantasy analysis; it does not guarantee player participation, future results, or a matchup win.

## Data and scoring

- Source: NBA regular-season schedule and player-game logs retrieved using `nba_api`.
- Cohort: 32 selected players, listed in `examples/players_32.json`.
- Seasons: 2024–25 and 2025–26.
- Stored player-game rows: 4,118, comprising 2,274 and 1,844 per season.
- Usable rows: 4,054 after the initial unavailable-history rows are removed.
- Associated storage: 30 teams, 32 players, and 2,460 regular-season schedule games.
- Fantasy scoring used in the experiment: PTS 1.0, REB 1.2, AST 1.5, STL 3.0, BLK 3.0, TOV -1.0. Saved artifact metadata is the authoritative configuration for inference.

## Features and validation

`FP_AVG_5` and `FP_AVG_10` are means over prior games, using a one-game shift and at least one preceding observation. `REST_DAYS` is the calendar-day difference minus one. Features are prepared independently for each player/season.

Rolling minutes (`MIN_AVG_5`, `MIN_AVG_10`) were evaluated as additional features. The selected release uses the three-feature set because it produced the best validation Linear Regression result. This was a validation choice; the reserved test set was not used to select the model/feature set.

| Split | Range | Rows |
|---|---|---:|
| Train | 2024-10-24–2025-11-23 | 2,639 |
| Validation | 2025-11-24–2026-01-30 | 730 |
| Test | 2026-01-31–2026-04-12 | 685 |

Date boundaries keep games from the same calendar date in the same split. This is a chronological player-game evaluation, not a split holding out entire players.

## Models

- **Linear Regression:** scikit-learn ordinary least squares, fitted on the selected feature columns. Selected on validation MAE.
- **Random Forest:** 100 trees, `min_samples_leaf=5`, `random_state=42`, `n_jobs=-1`.
- **PyTorch:** input → Linear(16) → ReLU → Linear(8) → ReLU → Linear(1), with a training-only StandardScaler; Adam, learning rate 0.001, MSE training/validation loss, maximum 3,000 epochs, patience 30, seed 42, and restoration of the best validation weights.

PyTorch early stopping monitors MSE, while model comparisons report MAE. They are different objectives. Scaling is fitted only on training data and reused at validation, test, and inference time.

## Results

| Model | Validation MAE | Test MAE | Test improvement over baseline |
|---|---:|---:|---:|
| Linear Regression | 8.8247 | 9.0210 | 3.0393% |
| PyTorch | 8.8802 | 9.0371 | 2.8666% |
| Rolling mean, 5 games | 9.2929 | 9.3038 | 0% |
| Random Forest | 9.0761 | 9.6675 | -3.9088% |

Improvement is `(baseline MAE - model MAE) / baseline MAE × 100`. Negative values indicate worse performance. MAE is in fantasy-point units; it is not percentage accuracy or an uncertainty interval.

No significance test or calibrated prediction intervals were established. The Linear Regression/PyTorch MAE gap is small and should not be described as a decisive performance advantage.

## Evaluation versus forecasting

The saved test rows represent one-game-ahead predictions. Each row can use actual results from earlier dates, including earlier games within the test period, while excluding the current/future game's outcome from its features.

Multi-day API forecasts instead hold completed-game history fixed before `as_of_date` for every day. Their rest-day feature can account for supplied intervening schedule dates, assuming participation. As a result, the individual-game test MAE is not a directly measured error rate for a week forecast made at its start.

Public/local response parity checks validate implementation consistency and deployment behavior; they do not provide a second independent accuracy study.

## Artifact provenance

Release: https://github.com/Ibrahim7811/fantasy-basketball-analytics/releases/tag/models-v1

Package: `32_players_3_features_v1.zip`

SHA-256:

```text
4cda7eb4c7395d7223358af196456c39afedb236f98fc0155a5bdaef49a1f191
```

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `linear_regression.pkl` | 1,521 | `9fb370abc0240e8d6566ef9d5c65dcaa78f453ff62c9cbca05f0bc51eed7d868` |
| `random_forest.pkl` | 3,885,755 | `68195d65f1a82205487c9c7f6260c3d73e5749481a3b8c0bcd547606e026a8ac` |
| `neural_network.pt` | 5,929 | `3cb430248e466627a09c44c63820229a17e94450ac931152fa54ec29403a0019` |

The Dockerfile pins the ZIP digest. `install_models` then checks each file against the manifest before installation. These checks establish agreement with the pinned artifacts; load only trusted pickle/PyTorch bundles.

For exact frozen-report arithmetic:

```bash
python3 -m scripts.verify_metrics
```

To reconstruct a development dataset, use `python3 -m scripts.bootstrap_data`. NBA responses can change or become unavailable. A fresh fetch is not an immutable copy of the original training snapshot. Re-training on newly fetched records or a different numerical environment may change coefficients, epochs, and predictions.

The training library remains available through `build_training_dataset` and `train_and_save_models`. To recreate the experiment, use the listed scoring weights and three columns, split at the fixed dates above, keep the test set reserved, and save retrained artifacts to a new directory rather than replacing `models-v1`.

## Constraints

Selected cohort; no live injury/news feed; no verified future participation; no league-wide or unseen-player claim; no separate weekly matchup accuracy measurement; no guarantee that another fantasy scoring system has the same MAE.

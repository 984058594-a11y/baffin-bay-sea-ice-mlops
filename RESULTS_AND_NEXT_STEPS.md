# Baffin Bay: verified raw-data results (2026-11-25)

## What was actually run

- Reprocessed **31 distinct** RCMS1SIM observation-start-date NetCDF files (2025-12-30 to 2026-01-31) from this conversation's individual `.nc` uploads plus three earlier ZIP archives. Any duplicate raw file start date was ignored; Jan 8 and Jan 30 had no files in the provided inventory. This is not evidence those files never existed on ECCC's server.
- EASE2 study box: latitude 70–73 N, longitude -65 to -60 W, 1,519 candidate fixed grid cells per observation window. Dataset pairs a historical start date `s` with a future observation start `s+3 days`; valid u/v are required at both dates. `samples`, `ccorr`, `wet_uncertainty`, `dry_uncertainty` come **only from historical windows**.
- **9,423** valid grid-cell × time-window pairs from **20** nonempty pairs (27 possible file pairs including 7 with no overlapping valid cells), not 9,423 independent dates; **31** daily quality records. No artificial label imputation.
- All 9,423 paired rows contained finite values for the four extra quality variables, although unpaired raw cells may be missing them.
- Strict purged *historical observation* splits: train 2025-12-30 through 2026-01-09 (2,561 rows; 8 dates); validation 2026-01-15–16 (1,264 rows; 2 dates); test 2026-01-24–26 (824 rows; 2 dates with valid pairs). Each sample spans 6 calendar days (source start through future end); different partitions' observation spans don't overlap. **This does not verify actual product issue-time availability**.

## Actual experimental results

Primary metric: mean Euclidean 2D vector error in km/day, lower is better. Values below are **validation results**, not training error.

| Candidate | Features | Validation error |
| --- | --- | ---: |
| Persistence | u_now, v_now | **14.911** |
| Ridge basic (alpha=1) | x, y, u_now, v_now | 16.611 |
| Ridge + quality | basic + samples, ccorr, wet_uncertainty, dry_uncertainty | 28.440 |
| PyTorch FNN basic | basic | 16.114 |
| PyTorch FNN + quality | basic + quality | 16.521 |

Selected using validation only: **Persistence**. Its held-out test mean vector error was **4.789 km/day** on 824 paired grid-time rows. The lower test error does **not** demonstrate a performance improvement or generalization; the periods have different motion conditions.

These are exploratory **PyTorch** network experiments, not TensorFlow/Keras. The separate `src/baffin/tf_experiments.py` offers TensorFlow/Keras training code, but it has **not been executed** in this environment because TensorFlow is unavailable. Do not claim Keras course compliance until it runs successfully.

**Quality features did not improve validation accuracy in this split.** Ridge with quality features got substantially worse. This may reflect distribution shift, noisy associations, multicollinearity, limited observation dates, or outliers; none of these causes has been established. Further comparisons need additional dates and controlled feature ablations.

## Data-quality findings

Coverage is `valid u-and-v cells / 1519 * 100%` for each available observation window. Of 31 source dates, **7 fell below the illustrative 10% threshold**: Jan 5, 14, 17, 20, 26, 28, 29. Some are 0%; a low-coverage file is flagged, not automatically deleted or retrained upon. See `reports/v3/monitoring_report.json` and `data/processed/daily_coverage.csv`.

## Running the code

From the unzipped project root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
pytest -q
python -m baffin.experiments_v3 --data data/processed/raw_paired_dataset.csv --out artifacts/v3 --no-torch
python -m baffin.monitor --csv data/processed/daily_coverage.csv --out reports/v3/monitoring_report.json
uvicorn baffin.selected_api:app --host 127.0.0.1 --port 8000
```

The `--no-torch` command runs three models (persistence, two Ridge variants) and may overwrite the saved selected-model artifact with a new selection from those three. To reproduce all five candidates install the optional torch requirements and **omit `--no-torch`**:

```bash
pip install -r requirements-experiments.txt
python -m baffin.experiments_v3 --data data/processed/raw_paired_dataset.csv --out artifacts/v3 --epochs 120
```

Example API request (while service is running):

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"x":-1746875,"y":-815625,"u_now":-2.0,"v_now":1.0}'
```

The included selected artifact is Persistence, so the reply is u=-2, v=1, speed=sqrt(5). The service rejects malformed numbers, and will reject missing quality features if a quality-augmented sklearn model is selected later. Out-of-domain projected coordinates are **not yet checked**; don't claim otherwise.

To rebuild the dataset from your local raw `.nc` files and previous ZIPs:

```bash
python -m baffin.raw_pipeline /path/to/raw/*.nc /path/to/archives/*.zip --out data/processed --min-coverage-pct 10
```

`raw_pipeline` currently expects the specific RCMS1SIM v1 2880×2880 HDF5 layout and fixed, verified slice indices; generalizing to other products requires adapting them. The full raw `.nc` files are **not** included in this code ZIP because they total several gigabytes. Provided CSV/provenance allow downstream experiments to run without re-downloading them.

Optional TensorFlow experiment command, **not yet run**:

```bash
pip install -r requirements-tensorflow.txt
python -m baffin.tf_experiments --data data/processed/raw_paired_dataset.csv --out artifacts/tf
```

## Remaining deliverables (not implemented/verified)

1. Verify ECCC product first-availability timestamps and define a forecast issue time that precedes every label observation. Until then these are retrospective associations, not validated real-time forecasts.
2. Execute **actual TensorFlow/Keras** experiments and provide tracked experiment logs (e.g. MLflow). Existing JSON files are an elementary alternative to proper experiment tracking.
3. Verify Docker build and GitHub Actions in a real environment (files supplied but not executed in those services).
4. Add continuous prediction/service metrics, delayed-label scoring, and an **implemented** blocking/quarantine action; current monitoring produces a report but does not enforce downstream action.
5. Improve prediction contract with allowed-region checks, timestamps, and extra feature requirements; confirm data source license/attribution and finalize report/contribution statement.

Use this prototype for research/course demonstrations only; it is **not** a navigation or safety-critical prediction service.

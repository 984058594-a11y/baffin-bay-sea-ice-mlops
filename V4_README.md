# Baffin Bay v4: end-to-end modeling-to-serving rehearsal

**Honesty / scope:** Data are retrospective 2025-12 to 2026-01 ECCC RCMS1SIM-derived paired measurements. This archive contains the 9,423-row processed source and provenance, **not the 31 raw NetCDF files**, so raw extraction from NetCDF cannot be reproduced offline from the ZIP alone. Product availability times have not been verified. No live forecasting claim.

## What changed
- `src/baffin/pipeline_v4.py`: validates processed source schema, finite features, unique date/grid keys, three-day target-offset rule, nonnegative quality sample counts; enforces purged chronological partitions, logs SHA256, reports duplicate validation days; trains baseline, Ridge, Ridge + `samples`, Keras Basic, Keras Quality; tracks parameters and validation metrics and per-day diagnostics; saves Keras preprocessing and artifacts; selects using validation MVE; calculates holdout results only after selection.
- `src/baffin/selected_api.py`: serves selected Persistence, sklearn, **or Keras** artifact, with correct scaler. Normal request + nonnumeric input tests.
- `reports/v4/monitoring_report.json`: repeatable historical data coverage threshold report, not a live monitoring daemon or alerting service.
- `Makefile`, `Dockerfile.v4`, `Dockerfile.tensorflow`, `tests/test_pipeline_v4.py`, GitHub Actions CI config.

## Run on local computer (repository root)
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-keras-rehearsal.txt
make validate
make test
make train-rehearsal
make monitor
make serve
```
Go to http://127.0.0.1:8000/docs and POST to `/predict`:
```
{"x":-1746875,"y":-815625,"u_now":-2.0,"v_now":1.0}
```
Invalid e.g. `"x":"invalid"` yields 422.

**For the mandatory actual TensorFlow experiment**: in a clean Python 3.11 virtual environment `pip install -r requirements-tensorflow.txt`, then `make train`. This must be **actually executed and checked on a TensorFlow-capable machine**; it has NOT run in the assistant environment. Keras 3 with backend=torch does NOT count as TensorFlow. Run model selection and API smoke tests again after switching backends. The v4 archive currently contains **torch-backend Keras** artifacts. Using the TensorFlow Dockerfile without retraining will intentionally fail backend validation if a Keras model was selected.

## Verified local rehearsal (Keras 3 torch backend, seed=42, max epochs=60)
All five candidates trained on the original fixed split. Validation MVE (km/day): Persistence 14.911, Ridge Basic 16.611, Ridge + samples 15.842, Keras Basic 14.122, Keras Quality 17.825. Selected **keras_basic**, held-out Test MVE 10.138 (not independently validated for real-time forecasting). API returned 200 for valid input, 422 for malformed input. `pytest`: 15 passed, 2 skipped. Monitor: 7/31 dates below 10% coverage. These are exploratory outcomes, not a proven superiority claim.

**Critical:** Validation dates Jan 15/16 carry identical feature/target fields. Keras winning this one duplicated-date validation does **not** overturn earlier robustness checks that favored Persistence. A stronger independent temporal evaluation is needed before final selection. Do not use test score for feature or hyperparameter decisions. Keras training may be nondeterministic across devices/backends.

## Reproduction notes
- Every run writes `artifacts/v4/run_report.json` including feature definitions, hyperparameters, backend identity, seed, data SHA256, validation rows and per-date error, selected model and holdout MVE.
- Keras `.keras` weights and `*_preprocessing.joblib` must be deployed together. Selected API finds them relative to `BAFFIN_SELECTED_MODEL_PATH`.
- Original validation/time split is retained, no source values modified.
- Dockerfiles are provided, but Docker build/run were **not tested** here.
- CI workflow is prepared but remote GitHub execution is **not confirmed**.
- The monitoring report identifies coverage drops but has no automated block/retrain/rollback action.
- No cloud deployment; API only local TestClient smoke-tested.
- Original earlier v3 results are preserved under `artifacts/v3/`.
- Acknowledge the team's data work and AI-assisted coding in the final submission, as requested by the course rubric.

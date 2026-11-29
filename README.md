# Baffin Bay MLOps — evidence-based starter prototype

## Status / limitations
This is a **retrospective proof of concept** built using Kiruthika's processed `initial_ml_dataset.csv`. It does NOT claim live forecast validity: the ECCC satellite product availability/release timestamps have not been independently verified. The label is the observed u/v in a window beginning three days after the input observation window begins. At a real issue date the input window might not be published yet. **Confirm with instructor before operational deployment.**

## Current actual inputs / outputs
- X: `x`, `y`, `u_now`, `v_now` from a fixed EASE2 cell.
- Y: `u_future`, `v_future` in km/day.
- Date is for chronological evaluation, not a feature.
- Latitude/longitude, samples, ccorr and wet/dry uncertainty are **not** included in this first-pass model; they are possible extensions and raw quality signals.

## Quickstart (run from repository root)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m baffin.train --skip-keras
python -m baffin.monitor
pytest -q
uvicorn baffin.api:app --host 127.0.0.1 --port 8000
```
Then in another terminal:
```bash
curl -X POST 'http://127.0.0.1:8000/predict' -H 'Content-Type: application/json' \
  -d '{"x":-1746875,"y":-815625,"u_now":-2.0,"v_now":1.0}'
```

For Keras experiments (requires TensorFlow or Keras-compatible PyTorch backend):
```bash
PYTHONPATH=src python -m baffin.train --epochs 45
```
The Keras code trains two architecture variants, chooses by validation score, and saves artifacts. This starter's API **currently serves Ridge only** (not necessarily the validation-selected Keras model). Final model serving/version consistency remains a TODO.

## Current evidence
- `artifacts/evaluation.json`: persistence, ridge and available Keras experiment outputs, using same fixed date partitions.
- `reports/daily_coverage.csv`: independently audited 13 ECCC .nc windows in a fixed study box.
- `reports/monitoring_report.json`: repeatable monitoring report with <10% coverage alert.
- Tests: feature schema, no-overlap chronology, evaluation metrics, monitoring, API health/invalid/valid request.

## Data provenance and evaluation caveat
The 9,396-row processed CSV came from Kiruthika's exploratory Notebook; its raw source inventory is pending team verification. The separate coverage audit examines 13 files shared by David and is not necessarily the same raw-file set used for training. Validation/test data reflect a historical `start+3` label and are *not* a leakage-safe real-time forecast benchmark. Time-window embargo prevents overlapping observational windows across splits, but it does not solve release-time leakage.

## Next for the course rubric
1. Verify issue time and source publication timestamps; rebuild labels/features accordingly.
2. Integrate raw NetCDF preprocessing & validation into single configurable pipeline; version raw files.
3. Add MLflow (or equivalent) full experiment logs, deployment of selected model, monitoring prediction/service metrics, incident block rule, and tests/CI with representative raw dataset fixtures.
4. Address spatial dependence, temporal generalization, and low/variable valid-cell coverage.
5. Cite official ECCC RCMS1SIM source and acknowledge both teammates plus AI-assisted coding in project submission.

## NEW: Raw-source integration and actual experiments (Nov 25)

**Start with [`RESULTS_AND_NEXT_STEPS.md`](RESULTS_AND_NEXT_STEPS.md).** It reports the verified 31-file raw-data processing, 9,423 paired rows, five exploratory model experiments, selected-model inference API, and incomplete requirements. The included `data/processed` outputs and `artifacts/v3` are generated from original `.nc` uploads, not Kiruthika's earlier 9,396-row CSV. Do not pool or conflate those datasets.

- `src/baffin/raw_pipeline.py`: original HDF5 NetCDF extraction, matching, quality features, provenance.
- `src/baffin/experiments_v3.py`: strictly time-separated retrospective comparisons, raw-source feature ablations, saved selected candidate.
- `src/baffin/selected_api.py`: deployed candidate instead of the older hard-coded Ridge service.
- `src/baffin/tf_experiments.py`: **unverified** TensorFlow/Keras experimental runner, separate from exploratory torch results.
- `data/processed`: CSV results, daily coverage, pair summaries, provenance; `artifacts/v3`: actual validation/test evidence, selected artifact.

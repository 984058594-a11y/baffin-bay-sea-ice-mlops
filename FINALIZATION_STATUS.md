# Baffin Bay MLOps — verified status and next steps

This document records **actual local checks**, not a claim of production readiness.

## Frozen experiment design
- Original source: 9,423 valid paired observations from the processed historical dataset.
- Train: 2025-12-30 through 2026-01-09 (2,561 rows).
- Validation: 2026-01-15 through 2026-01-16 (1,264 rows).
- Test: 2026-01-24 through 2026-01-26 (824 rows).
- Metric: mean vector error (km/day); test is reserved until selection.
- Models of interest: Persistence, Ridge and basic-feature FNN. Extra-feature experiments remain historical diagnostics, not further tuning objectives.
- **Validation caveat:** Jan 15 and Jan 16 have identical feature/target observations; date-level independent evidence is limited. Do not claim statistical superiority on new future periods.

## Recorded v4 Keras 3/Torch rehearsal (not TensorFlow)
- Keras basic FNN validation MVE: **14.122** km/day.
- Persistence validation MVE: **14.911** km/day.
- Ridge basic validation MVE: **16.611** km/day.
- Ridge + samples: **15.842** km/day (additional-feature reference only).
- Selected artifact: `artifacts/v4/selected_model.joblib` -> `keras_basic` with **torch backend**.
- Full run details: `artifacts/v4/run_report.json`.

## Local verification performed
- `PYTHONPATH=src python -m pytest -q`: **15 passed, 2 skipped**.
- `PYTHONPATH=src python -m compileall -q src`: **passed**.
- `KERAS_BACKEND=torch PYTHONPATH=src python verify_demo.py`: passed the real saved Keras model load, health (200), valid prediction (200), bad input (422), and the saved monitoring report (7 anomalies).
- Local FastAPI TestClient is **not** a deployed server; Docker image build and remote GitHub Actions have **not been run**.

## Critical block: actual TensorFlow backend
- The execution environment used to prepare this ZIP has Python 3.13 and no TensorFlow installation; an attempted package installation returned no available matching distribution.
- Thus the archived Keras model uses **PyTorch as its backend**. This is **not** a verified TensorFlow/Keras result, and the course requirement for TensorFlow/Keras primary modeling is **not yet verified**.
- On a TensorFlow-compatible **Python 3.11** environment, run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tensorflow.txt
make test
make train
# This overwrites artifacts/v4 model files with new TensorFlow-trained artifacts.
# Then verify selected artifact with the correct new backend:
KERAS_BACKEND=tensorflow PYTHONPATH=src python verify_demo.py
```

**Important:** Make a backup of `artifacts/v4` before a TensorFlow run if you need to preserve rehearsal evidence. A TensorFlow run must generate a new validation report; do not transfer 14.122 from torch backend and label it TensorFlow. The preflight `make demo-check` is intentionally pinned to the current archived torch artifact; change the backend invocation only after retraining.

## Demonstration and monitoring
- Saved API is in `src/baffin/selected_api.py`: `make serve` after installing the correct backend.
- The existing `monitor.py` generates a **historical coverage report**, not a live agent, dashboard, or automatic quarantine. Of 31 coverage dates, seven were under the 10% threshold. Interpret the `action` field as a prescribed operational response, **not a verified automatic block**.
- Only historical observation data are included. The original raw NetCDF source files and actual product release/issue-time metadata are not in this ZIP; this is retrospective analysis, **not a validated operational forecast**.

## Presentation story
Data validity -> frozen chronological split -> Persistence vs Ridge vs FNN -> evidence-based candidate selection -> reproducible training artifacts -> API valid/invalid request demo -> monitoring incident -> tests/CI design -> limitations.

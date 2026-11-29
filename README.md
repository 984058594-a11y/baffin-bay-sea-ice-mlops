# Baffin Bay Sea Ice Motion Prediction — MLOps Research Prototype

**Course:** DTI 6302 — Machine Learning Operations  
**Project status (29 November 2026):** TensorFlow/Keras training, selected-model inference, local API serving, data and service monitoring, automated tests, and GitHub Actions CI have been demonstrated. This is a **retrospective research prototype, not an operational sea-ice forecast or public production service**.

## 1. Problem and scope

Sea-ice motion matters for understanding changing conditions in Baffin Bay. This project evaluates whether a small neural network can predict future observed motion components from current observations, while demonstrating an end-to-end, testable MLOps workflow.

- **Source:** Environment and Climate Change Canada (ECCC), RCMS1SIM sea-ice motion data in NetCDF format; cropped to a Baffin Bay study region (approximately 70–73°N, 60–65°W).
- **Prediction unit:** one grid-cell observation pair, separated by a three-day *start-date offset*.
- **Inputs (selected model):** `x`, `y` (EASE2 projected coordinates, not longitude/latitude), `u_now`, `v_now` (current motion components).
- **Targets:** `u_future`, `v_future` (future-window motion components, km/day). The API also returns speed magnitude.
- **Extra quality attributes tested:** `samples`, `ccorr`, `wet_uncertainty`, `dry_uncertainty`. These are not required by the final four-feature model.
- **Primary metric:** Mean Vector Error (MVE), in km/day; lower is better.
- **Operational prototype criteria:** validate input schema, return consistent predictions, and flag low input coverage or abnormal service response times.

**Critical availability limitation:** The actual publication/issue times of the ECCC source windows have **not** been independently verified. A historical three-day offset does not establish that observations would have been available to an operator at prediction time. Do **not** market this as validated real-time forecasting.

## 2. Architecture

```mermaid
flowchart TD
    A[ECCC RCMS1SIM NetCDF files] --> B[raw_pipeline: crop, validate, pair windows]
    B --> C[Processed paired CSV + provenance]
    C --> D[pipeline_v4: schema + temporal split]
    D --> E[Persistence / Ridge / TensorFlow FNN experiments]
    E --> F[Run report + model and scaler artifacts]
    F --> G[selected_api: FastAPI /predict]
    G --> H[Demo client / local Uvicorn HTTP request]
    A --> I[Daily coverage audit]
    I --> J[monitor.py: coverage report]
    G --> K[monitor_api_service.py: local TestClient latency/success report]
    L[GitHub Actions CI] --> M[Pytest + focused Ruff checks + compileall]
```

This diagram describes the logical workflow. It does **not** imply an always-on production monitoring agent, automatic retraining, or cloud deployment.

## 3. Dataset, validation and experimental split

The final raw-source-derived experiment dataset has **9,423** valid paired records. These should **not** be confused with an earlier exploratory **9,396-row** dataset derived from Kiruthika's processed notebook.

The final fixed evaluation uses **4,649** of those paired records:

| Partition | Dates (observation-window start) | Rows |
|---|---|---:|
| Training | 2025-12-30 through 2026-01-09 | 2,561 |
| Validation | 2026-01-15 through 2026-01-16 | 1,264 |
| Holdout test | 2026-01-24 through 2026-01-26 | 824 |

The remaining valid rows are not included in these fixed partitions. Temporal partitions are separated to reduce observation-window overlap; random row splitting would be inappropriate for correlated spatial and temporal measurements.

`pipeline_v4.validate_data` checks required columns, numeric/finite feature and target values, unique date/grid keys, valid date parsing, exactly three days between paired start dates, and nonnegative sample counts. The raw pipeline checks spatial-grid consistency and reports coverage. **Known limitation:** validation days 15 and 16 January contain identical feature/target fields, substantially reducing independent validation evidence; spatial/temporal generalization remains uncertain.

## 4. Tracked experiments and selected model

The *verified TensorFlow-backend run* used Keras with seed 42, up to 60 epochs (early stopping), batch size 128, and MSE optimization. The selected basic FNN has four inputs, Dense(32, ReLU), Dense(16, ReLU), and two output units; `StandardScaler` is fitted on training data and saved for serving.

| Candidate | Validation MVE (km/day) |
|---|---:|
| Persistence (`u_now`, `v_now`) | 14.911 |
| Ridge basic (4 features) | 16.611 |
| Ridge + `samples` (5 features) | 15.842 |
| **TensorFlow/Keras basic FNN (4 features)** | **14.602** |
| TensorFlow/Keras quality FNN (8 features) | 18.724 |

**Selected:** `keras_basic`, chosen by validation MVE before final holdout evaluation. **Holdout test MVE: 14.692 km/day.** Its validation improvement over Persistence is modest (~2.1%), and the duplicated validation field means no claim of demonstrated operational superiority is justified.

`artifacts/tf_final/run_report.json` (when retained from the verified run) and the training pipeline's `run_report.json` record configurations, validation results, per-date diagnostics, dataset SHA-256, seeds, split details, model selection and final test evaluation. Keras training history files and preprocessing/model artifacts provide additional traceability. These are file-based tracking records, **not** an MLflow or TensorBoard server.

**Note on older materials:** Other files in this repository (`train.py`, `api.py`, `V4_README.md`, `FINALIZATION_STATUS.md`) document earlier Ridge and/or Keras-with-Torch rehearsals. Those metrics and deployment paths are **not** the authoritative final TensorFlow evaluation described here.

## 5. Setup and reproducible training

Run the following from the **repository root** in a Python environment compatible with TensorFlow. These are POSIX/macOS/Colab shell commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tensorflow.txt
export PYTHONPATH=src
export KERAS_BACKEND=tensorflow
```

### Prepare data

Original NetCDF inputs and generated processed data are **not included in this GitHub repository**. Obtain the project's authorized ECCC RCMS1SIM source files or the team's verified processed-data backup. Do not substitute the older exploratory 9,396-row dataset.

To rebuild from raw NetCDF files, supply the downloaded files, directories, or ZIPs to the raw pipeline:

```bash
python -m baffin.raw_pipeline /path/to/your/raw_nc_directory \
  --out data/processed --horizon-days 3 --min-coverage-pct 10
```

This expects the source file naming pattern and NetCDF grid layout handled by `raw_pipeline.py`. Reproducing raw extraction requires the original raw-file inventory; a GitHub source checkout alone is insufficient.

### Train and select the final model

When `data/processed/raw_paired_dataset.csv` is available:

```bash
python -m baffin.pipeline_v4 \
  --data data/processed/raw_paired_dataset.csv \
  --out artifacts/tf_final \
  --backend tensorflow --epochs 60 --seed 42
```

The pipeline validates inputs, trains and compares the baseline and models, selects a candidate by validation MVE, saves the selected model and preprocessing, and reports the held-out test metric. The reported numbers above are from a **previously verified run**, not guaranteed exact rerun results across TensorFlow/hardware versions.

At minimum, keep together these three files for serving the selected Keras model:

```text
artifacts/tf_final/
    selected_model.joblib
    keras_basic.keras
    keras_basic_preprocessing.joblib
```

The final model artifacts were retained separately in `baffin_tensorflow_results.zip`, **not committed to GitHub**. To demo without retraining, restore these three files to the paths above. Do not unpickle untrusted artifacts.

## 6. Serving and demonstration

The **final** selected-model service is `baffin.selected_api:app`, **not** the older `baffin.api:app`.

From the repository root after setup and model restoration:

```bash
export PYTHONPATH=src
export KERAS_BACKEND=tensorflow
export BAFFIN_SELECTED_MODEL_PATH="$PWD/artifacts/tf_final/selected_model.joblib"
python -m uvicorn baffin.selected_api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"x":-1746875,"y":-815625,"u_now":-2.0,"v_now":1.0}'
```

Verified example response (values may differ if retrained):

```json
{
  "u_future": 0.6258571147918701,
  "v_future": -13.720284461975098,
  "speed_km_per_day": 13.734551429748535,
  "model_version": "keras_basic",
  "notice": "Retrospective research prototype only; publication/issue time not verified."
}
```

- `/health` returned **HTTP 200**.
- A valid `/predict` request returned **HTTP 200**; an invalid numeric input (e.g. `"x": "invalid"`) returned **HTTP 422**.
- The same selected-model prediction was reproduced through a **separately running local Uvicorn server** and an HTTP client, not only FastAPI `TestClient`.
- Serving loads the saved training-time `StandardScaler` from the selected model's preprocessing artifact.
- The independent server test was performed on Colab **localhost**, not on a public endpoint. The server in that check was stopped after the test.
- Dockerfiles are present but **Docker build/run has not been verified**. No public cloud service, auto-deployment, or production SLA is claimed.

A saved Colab notebook (`Baffin_Bay_Final_Demo`) was successfully used in fresh runtimes to restore the project ZIP plus separate model ZIP and run inference. It does **not** automatically contain its prior runtime filesystem or model files.

## 7. Monitoring

### A. Data quality: valid sea-ice coverage

The committed `reports/daily_coverage.csv` is an independent **13-date** historical audit, not necessarily the exact same inventory used for final training. Generate a repeatable report:

```bash
PYTHONPATH=src python -m baffin.monitor \
  --csv reports/daily_coverage.csv \
  --threshold 10 \
  --out reports/monitoring_report.json
```

Observed outcome: **2 of 13 dates** fell below 10% valid velocity coverage: **2026-01-05 (0%)** and **2026-01-14 (2.96%)**. Suggested action: flag/inspect upstream data and block affected windows from subsequent pairing **if an operational blocking step is implemented**. The current monitor produces a report and recommendation; it does not automatically quarantine data.

### B. API service performance: in-process smoke monitoring

The independent script `scripts/monitor_api_service.py` performs a warm-up and then records latency, HTTP status codes, success rate, errors and P95 latency over configurable local TestClient requests:

```bash
KERAS_BACKEND=tensorflow PYTHONPATH=src \
  python scripts/monitor_api_service.py \
  --model-path artifacts/tf_final/selected_model.joblib \
  --requests 10 --threshold-ms 250 \
  --output reports/api_service_monitoring.json
```

Verified fresh script run: **10/10 HTTP 200**, mean **133.76 ms**, P95 **149.91 ms**, maximum **151.47 ms**, no error alert and no latency alert. The 250 ms threshold is a **demonstration setting, not a validated service-level objective**. On a threshold breach or request errors, the report advises investigating latency, model loading and runtime resources; it does not send external notifications automatically. The script returns a nonzero exit status when its threshold/error alert condition is met.

**Scope:** These are local, in-process `TestClient` timings from Colab, *not* network latency or production benchmarks. A real deployment should also log endpoint latency, error rate and prediction distributions over time, and alert via an appropriate service. Since future observed labels arrive later, data coverage, API errors/latency and prediction distributions can be checked before ground-truth forecasting error is measurable.

Generated reports under `reports/` (other than the committed `daily_coverage.csv`) are normally ignored by `.gitignore`; store them as submission evidence separately if needed.

## 8. Testing, CI and repository practices

From the repository root:

```bash
PYTHONPATH=src python -m pytest -q
python -m compileall -q src
```

For the same focused static check used by CI (install `ruff` first):

```bash
ruff check src tests --select F821,F822,F823
```

- Verified Colab test outcome: **15 passed, 2 skipped**.
- GitHub Actions workflow: `.github/workflows/ci.yml` — installs `requirements.txt` (without TensorFlow), runs Pytest, **focused** Ruff checks (`F821,F822,F823`), and compilation on Python 3.11.
- The GitHub workflow was observed **green** after the monitoring script was committed.
- Because large training data and final models are intentionally excluded, some data-dependent tests are skipped in CI. A green CI result does **not** mean remote end-to-end TensorFlow training or Docker execution was tested.
- The API-service monitor was independently run on Colab; it is not yet a dedicated job in GitHub Actions.

`.gitignore` excludes raw NetCDF inputs, generated processed datasets, model artifacts, environments and most generated reports. Do not commit secrets or private credentials. The GitHub repository is private; the instructor/TA and teammate must be granted access for review.

## 9. Limitations, ethics and future work

1. ECCC source publication/availability timestamps are unverified: this is **not a validated operational three-day forecast**.
2. Validation contains duplicated date-level observations, and the sample period/region are narrow; out-of-period or cross-region performance is unproven.
3. Geographic/grid-cell dependencies can make per-row sample counts look larger than independent evidence.
4. Coverage anomalies may reduce usable observations; no automatic production blocking or retraining is implemented.
5. Service measurements use a small local TestClient sample; Docker, production availability, public networking and live telemetry remain unverified.
6. The 10% coverage and 250 ms latency thresholds are prototype demonstration rules, not established operational standards.
7. Inputs are geophysical observations, not personal data; nevertheless verify ECCC usage/attribution terms before release or redistribution.

Future work: verify real issue-time availability, expand independent temporal validation, evaluate forecast error and input drift when future labels arrive, test Docker/container deployment, and define production-ready service monitoring and alert routing.

## 10. Repository navigation, deliverables and attribution

| Location | Purpose |
|---|---|
| `src/baffin/raw_pipeline.py` | Original-source extraction and paired dataset preparation |
| `src/baffin/pipeline_v4.py` | Validated TensorFlow training, experiments and artifact selection |
| `src/baffin/selected_api.py` | Selected-model FastAPI inference |
| `src/baffin/monitor.py` | Historical data coverage monitoring |
| `scripts/monitor_api_service.py` | Reproducible local service monitoring |
| `tests/` | Automated unit and API tests |
| `.github/workflows/ci.yml` | GitHub Actions CI |
| `reports/daily_coverage.csv` | Committed data-monitoring input |
| `RESULTS_AND_NEXT_STEPS.md` | Earlier project results; distinguish historical experiments |
| `V4_README.md`, `FINALIZATION_STATUS.md` | Earlier *Torch-backend* rehearsal; historical, not final TensorFlow evidence |

**Team:** Kiruthika and project teammate(s). Kiruthika contributed exploratory processed-data work. A final **contribution statement specifying each member's verified responsibilities** must be supplied with the report; do not infer contributions from GitHub commits alone.

**Attribution:** ECCC RCMS1SIM source data; Python, TensorFlow/Keras, scikit-learn, FastAPI, pytest, GitHub Actions, and other open-source project dependencies. AI-assisted coding/documentation was used and should be acknowledged in the final course submission, with human verification of results and limitations.

**Evidence to submit separately:** final TensorFlow `run_report.json` and training artifacts/version details; data validation/provenance records; screenshot or log of GitHub Actions success; local Uvicorn valid/invalid API demo; data and API service monitoring reports; architecture diagram (above or as a standalone exported figure); 6–10-page project report; and team contribution statement.

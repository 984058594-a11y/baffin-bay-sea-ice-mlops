
"""Repeatable local FastAPI TestClient service-monitoring smoke test.

Run from the project root after installing API/model dependencies:

    PYTHONPATH=src python scripts/monitor_api_service.py \
        --model-path artifacts/tf_final/selected_model.joblib

This measures in-process TestClient latency, not public-network performance.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile, equivalent to NumPy's default method."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("No latency measurements available")
    position = (len(ordered) - 1) * pct / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="artifacts/tf_final/selected_model.joblib")
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--threshold-ms", type=float, default=250.0)
    parser.add_argument("--output", default="reports/api_service_monitoring.json")
    args = parser.parse_args()

    if args.requests < 1 or args.threshold_ms <= 0:
        parser.error("--requests must be >= 1 and --threshold-ms must be > 0")

    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.is_file():
        print(f"Model artifact not found: {model_path}", file=sys.stderr)
        print("Restore the final model ZIP before running this monitor.", file=sys.stderr)
        return 2

    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ["BAFFIN_SELECTED_MODEL_PATH"] = str(model_path)

    try:
        from fastapi.testclient import TestClient
        from baffin.selected_api import app
    except (ImportError, OSError) as exc:
        print(f"Could not import API/dependencies: {exc}", file=sys.stderr)
        print("Install the project's dependencies and run with PYTHONPATH=src.", file=sys.stderr)
        return 2

    payload = {"x": -1746875, "y": -815625, "u_now": -2.0, "v_now": 1.0}
    latencies_ms: list[float] = []
    statuses: list[int] = []
    errors: list[str] = []

    with TestClient(app) as client:
        # Warm up model loading and runtime initialization outside measured requests.
        try:
            warmup = client.post("/predict", json=payload)
            if warmup.status_code != 200:
                print(f"Warmup failed: HTTP {warmup.status_code} {warmup.text[:300]}", file=sys.stderr)
                return 2
        except Exception as exc:
            print(f"Warmup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

        for _ in range(args.requests):
            started = time.perf_counter()
            try:
                response = client.post("/predict", json=payload)
                statuses.append(response.status_code)
            except Exception as exc:
                statuses.append(0)
                errors.append(f"{type(exc).__name__}: {exc}")
            finally:
                latencies_ms.append((time.perf_counter() - started) * 1000)

    success_rate = 100 * sum(code == 200 for code in statuses) / len(statuses)
    p95 = percentile(latencies_ms, 95)
    report = {
        "monitor_type": "api_service_performance",
        "environment": "FastAPI local in-process TestClient",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request_count": len(statuses),
        "success_rate_pct": round(success_rate, 2),
        "mean_latency_ms": round(mean(latencies_ms), 2),
        "p95_latency_ms": round(p95, 2),
        "max_latency_ms": round(max(latencies_ms), 2),
        "p95_threshold_ms": args.threshold_ms,
        "latency_alert": p95 > args.threshold_ms,
        "error_alert": success_rate < 100,
        "status_codes": statuses,
        "errors": errors,
        "action_if_alert": "Investigate API/model latency, errors, and runtime resource usage",
        "note": "Fresh local TestClient smoke-test measurement; not public-network or production benchmarking",
    }

    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output_path.resolve()}")
    return 0 if not (report["latency_alert"] or report["error_alert"]) else 1


if __name__ == "__main__":
    sys.exit(main())

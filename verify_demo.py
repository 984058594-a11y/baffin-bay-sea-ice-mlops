"""Offline smoke rehearsal for the archived v4 Keras/Torch prototype.

Usage: KERAS_BACKEND=torch PYTHONPATH=src python verify_demo.py
Runs against FastAPI's in-process TestClient, not a real network service.
"""
import json
import os
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from baffin.pipeline_v4 import validate_data
from baffin.selected_api import app, model_artifact


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    rows = len(validate_data('data/processed/raw_paired_dataset.csv'))
    selected = joblib.load('artifacts/v4/selected_model.joblib')
    if selected.get('type') == 'keras':
        expected = selected['keras_backend']
        if os.environ.get('KERAS_BACKEND') != expected:
            raise SystemExit(f'Run using KERAS_BACKEND={expected} (current model backend).')
    model_artifact.cache_clear()
    client = TestClient(app)
    health = client.get('/health')
    valid = client.post('/predict', json={'x': -1746875, 'y': -815625, 'u_now': -2.0, 'v_now': 1.0})
    invalid = client.post('/predict', json={'x': 'not-a-number', 'y': -815625, 'u_now': -2.0, 'v_now': 1.0})
    monitoring = json.loads(Path('reports/v4/monitoring_report.json').read_text())
    assert rows == 9423
    assert health.status_code == 200
    assert valid.status_code == 200, valid.text
    assert invalid.status_code == 422, invalid.text
    assert monitoring['anomaly_count'] == len(monitoring['anomalies'])
    print(json.dumps({
        'validated_rows': rows,
        'selected_model': selected['version'],
        'selected_backend': selected.get('keras_backend', 'none'),
        'api_health_http': health.status_code,
        'api_prediction_http': valid.status_code,
        'api_prediction': valid.json(),
        'bad_input_http': invalid.status_code,
        'monitoring_anomalies': monitoring['anomaly_count'],
        'scope': 'offline API smoke test, not TensorFlow training or production deployment',
    }, indent=2))

if __name__ == '__main__':
    main()

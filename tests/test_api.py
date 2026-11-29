from fastapi.testclient import TestClient
from baffin.api import app

def test_health():
    r=TestClient(app).get('/health')
    assert r.status_code==200

def test_invalid_prediction():
    r=TestClient(app).post('/predict',json={'x':'not-number','y':0,'u_now':2,'v_now':1})
    assert r.status_code==422

def test_predict_with_artifact(tmp_path, monkeypatch):
    import joblib
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from baffin.api import artifact

    x = np.array([
        [0, 0, 1, 2],
        [1, 1, 2, 3],
        [2, 2, 3, 4],
        [3, 3, 4, 5],
    ], dtype=float)

    y = np.array([
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
    ], dtype=float)

    scaler = StandardScaler().fit(x)
    model = Ridge().fit(scaler.transform(x), y)

    path = tmp_path / 'test_ridge.joblib'
    joblib.dump({'model': model, 'scaler': scaler}, path)

    monkeypatch.setenv('BAFFIN_MODEL_PATH', str(path))
    artifact.cache_clear()

    try:
        r = TestClient(app).post(
            '/predict',
            json={'x': -1746875, 'y': -815625, 'u_now': -2, 'v_now': 1}
        )
        assert r.status_code == 200
        assert {'u_future', 'v_future', 'speed_km_per_day'}.issubset(r.json())
    finally:
        artifact.cache_clear()


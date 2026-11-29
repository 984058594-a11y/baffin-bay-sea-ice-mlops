from fastapi.testclient import TestClient
from baffin.api import app

def test_health():
    r=TestClient(app).get('/health')
    assert r.status_code==200

def test_invalid_prediction():
    r=TestClient(app).post('/predict',json={'x':'not-number','y':0,'u_now':2,'v_now':1})
    assert r.status_code==422

def test_predict_with_artifact():
    r=TestClient(app).post('/predict',json={'x':-1746875,'y':-815625,'u_now':-2,'v_now':1})
    assert r.status_code==200
    assert {'u_future','v_future','speed_km_per_day'}.issubset(r.json())

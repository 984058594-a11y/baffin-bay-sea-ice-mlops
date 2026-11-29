import json
from pathlib import Path
import pandas as pd
import pytest
from baffin.pipeline_v4 import validate_data
from baffin.selected_api import app,model_artifact
from fastapi.testclient import TestClient


def test_real_validated_data():
    if not Path('data/processed/raw_paired_dataset.csv').exists():
        pytest.skip('Full dataset not available in CI')
    df=validate_data('data/processed/raw_paired_dataset.csv')
    assert len(df)==9423


def test_three_day_label_rule(tmp_path):
    if not Path('data/processed/raw_paired_dataset.csv').exists():
        pytest.skip('Full dataset not available in CI')
    df=pd.read_csv('data/processed/raw_paired_dataset.csv').head(2)
    df.loc[df.index[0],'future_date']='2026-02-27'
    f=tmp_path/'bad.csv';df.to_csv(f,index=False)
    with pytest.raises(ValueError,match='three days'):validate_data(f)


def test_serving_v4(tmp_path,monkeypatch):
    import joblib
    p=tmp_path/'selected_model.joblib'
    joblib.dump({'type':'persistence','features':['u_now','v_now'],'version':'persistence'},p)
    monkeypatch.setenv('BAFFIN_SELECTED_MODEL_PATH',str(p))
    model_artifact.cache_clear()
    api=TestClient(app)
    assert api.get('/health').status_code==200
    r=api.post('/predict',json={'x':1,'y':2,'u_now':3,'v_now':4})
    assert r.status_code==200 and r.json()['speed_km_per_day']==5
    assert api.post('/predict',json={'x':1,'y':2,'u_now':3}).status_code==422
    assert api.post('/predict',json={'x':'bad','y':2,'u_now':3,'v_now':4}).status_code==422
    model_artifact.cache_clear()

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from baffin.experiments_v3 import partition,run
from baffin.selected_api import app,model_artifact

def fake_dataset():
    rows=[]
    for day in ['2026-01-03','2026-01-09','2026-01-15','2026-01-16','2026-01-24','2026-01-26']:
        for cell in range(4):
            rows.append(dict(date=day,future_date='2026-02-01',x=cell,y=1.,u_now=float(cell),
            v_now=1.,u_future=float(cell)+1,v_future=1.2,samples=5,ccorr=0.6,
            wet_uncertainty=2.,dry_uncertainty=1.))
    return pd.DataFrame(rows)

def test_purged_splits():
    tr,va,te=partition(fake_dataset())
    assert pd.to_datetime(tr.date).max()+pd.Timedelta(days=5) < pd.to_datetime(va.date).min()
    assert pd.to_datetime(va.date).max()+pd.Timedelta(days=5) < pd.to_datetime(te.date).min()

def test_model_results_and_selected_api(tmp_path,monkeypatch):
    src=tmp_path/'data.csv';fake_dataset().to_csv(src,index=False)
    out=tmp_path/'out'
    r=run(src,out,torch_enabled=False)
    assert len(r['experiments'])==3
    assert r['selected_heldout_test']['n']==8
    monkeypatch.setenv('BAFFIN_SELECTED_MODEL_PATH',str(out/'selected_model.joblib'))
    model_artifact.cache_clear()
    client=TestClient(app)
    res=client.post('/predict',json={'x':1,'y':1,'u_now':1,'v_now':1})
    assert res.status_code==200
    assert 'u_future' in res.json()
    assert client.post('/predict',json={'x':'invalid','y':1,'u_now':1,'v_now':1}).status_code==422
    model_artifact.cache_clear()

def test_missing_quality_rejected(tmp_path):
    bad=fake_dataset().drop(columns=['ccorr']); path=tmp_path/'bad.csv';bad.to_csv(path,index=False)
    with pytest.raises(ValueError,match='Missing columns'):run(path,tmp_path/'out',torch_enabled=False)

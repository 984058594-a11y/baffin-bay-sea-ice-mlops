from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from baffin.core import metrics,load_dataset,split_by_observation_window
from baffin.monitor import check_coverage

def test_metrics():
    v=metrics(np.array([[0,0]]),np.array([[3,4]]))
    assert v['vector_euclidean_mae']==5 and v['component_mae']==3.5

def test_dataset_and_splits():
    if not Path('data_initial_ml_dataset.csv').exists():
        pytest.skip('Full dataset not available in CI')
    df=load_dataset('data_initial_ml_dataset.csv')
    tr,va,te=split_by_observation_window(df)
    assert len(tr)>0 and len(va)>0 and len(te)>0
    assert tr.date.max()+pd.Timedelta(days=5)<va.date.min()
    assert va.date.max()+pd.Timedelta(days=5)<te.date.min()

def test_missing_feature(tmp_path):
    p=tmp_path/'bad.csv';pd.DataFrame({'date':['2026-01-01']}).to_csv(p,index=False)
    with pytest.raises(ValueError):load_dataset(p)

def test_monitoring():
    r=check_coverage('reports/daily_coverage.csv',threshold=10)
    assert r['anomaly_count']>=1

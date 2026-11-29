"""Serve validation-selected artifact, with Keras support and explicit research disclaimer."""
import os
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

app=FastAPI(title='Baffin Bay selected-model demo',version='0.4.0')
class PredictRequest(BaseModel):
    x:float
    y:float
    u_now:float
    v_now:float
    samples:float|None=None
    ccorr:float|None=None
    wet_uncertainty:float|None=None
    dry_uncertainty:float|None=None
    @field_validator('x','y','u_now','v_now','samples','ccorr','wet_uncertainty','dry_uncertainty')
    @classmethod
    def finite(cls,v):
        if v is not None and not np.isfinite(v):raise ValueError('All numeric values must be finite')
        return v

@lru_cache(maxsize=1)
def model_artifact():
    path=Path(os.getenv('BAFFIN_SELECTED_MODEL_PATH','artifacts/v4/selected_model.joblib'))
    if not path.exists():raise FileNotFoundError(str(path))
    art=joblib.load(path)
    if art['type']=='keras':
        backend=art['keras_backend']
        os.environ['KERAS_BACKEND']=backend
        import keras
        if keras.backend.backend()!=backend:raise RuntimeError(f'Keras backend mismatch: {keras.backend.backend()} != {backend}')
        art['_model']=keras.models.load_model(path.parent/art['model_file'])
        art['_preprocessing']=joblib.load(path.parent/art['preprocessing_file'])
    return art

@app.get('/health')
def health():return {'status':'ok','research_only':True}

@app.post('/predict')
def predict(req:PredictRequest):
    try:art=model_artifact()
    except FileNotFoundError as ex:raise HTTPException(503,f'Missing model artifact: {ex}') from ex
    values=req.model_dump()
    missing=[f for f in art['features'] if values.get(f) is None]
    if missing:raise HTTPException(422,f'Missing selected-model features: {missing}')
    if art['type']=='persistence':u,v=req.u_now,req.v_now
    elif art['type']=='sklearn_pipeline':
        import pandas as pd
        u,v=art['model'].predict(pd.DataFrame([{f:values[f] for f in art['features']}]))[0]
    elif art['type']=='keras':
        import pandas as pd
        frame=pd.DataFrame([{f:values[f] for f in art['features']}])
        x=art['_preprocessing']['scaler'].transform(frame).astype('float32')
        u,v=art['_model'].predict(x,verbose=0)[0]
    else:raise HTTPException(503,'Unsupported selected artifact type')
    return {'u_future':float(u),'v_future':float(v),'speed_km_per_day':float(np.hypot(u,v)),
            'model_version':art['version'],
            'notice':'Retrospective research prototype only; publication/issue time not verified.'}

"""Minimal validated inference API. No future label accepted or used."""
import os
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

app=FastAPI(title='Baffin Bay Motion Prototype',version='0.1.0')
class PredictionRequest(BaseModel):
    x:float
    y:float
    u_now:float
    v_now:float
    @field_validator('x','y','u_now','v_now')
    @classmethod
    def finite(cls,v):
        if not np.isfinite(v):raise ValueError('Numeric input must be finite')
        return v

@lru_cache

def artifact():
    file=Path(os.getenv('BAFFIN_MODEL_PATH','artifacts/active_ridge.joblib'))
    if not file.exists():raise FileNotFoundError(f'Run training first: {file}')
    return joblib.load(file)

@app.get('/health')
def health(): return {'status':'ok','service':'baffin-prototype'}

@app.post('/predict')
def predict(data:PredictionRequest):
    try: model=artifact()
    except FileNotFoundError as e:raise HTTPException(status_code=503,detail=str(e)) from e
    x=np.array([[data.x,data.y,data.u_now,data.v_now]],dtype='float64')
    u,v=model['model'].predict(model['scaler'].transform(x))[0]
    return {'u_future':float(u),'v_future':float(v),
            'speed_km_per_day':float(np.hypot(u,v)),
            'model_version':'ridge-v0.1',
            'notice':'Research demonstration only. Observation release timing not verified.'}

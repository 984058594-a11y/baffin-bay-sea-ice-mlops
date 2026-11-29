"""Reproducible retrospective pipeline; Keras 3 with explicit backend.

For course compliance run with --backend tensorflow in an environment with TensorFlow.
Keras/torch backend runs are *integration rehearsals*, not TensorFlow runs.
No raw values are modified, and test is evaluated only after validation selection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .core import metrics
from .experiments_v3 import BASIC, QUALITY, TARGET, partition


def validate_data(path):
    frame = pd.read_csv(path)
    required = ['date','future_date'] + BASIC + QUALITY + TARGET
    absent = sorted(set(required) - set(frame.columns))
    if absent: raise ValueError(f'Missing columns: {absent}')
    if frame.empty: raise ValueError('Empty dataset')
    for c in BASIC + QUALITY + TARGET:
        if not np.isfinite(pd.to_numeric(frame[c],errors='coerce')).all():
            raise ValueError(f'Non-finite or nonnumeric values: {c}')
    if frame.duplicated(['date','x','y']).any(): raise ValueError('Duplicate date/grid keys')
    frame['date'] = pd.to_datetime(frame.date, errors='raise').dt.strftime('%Y-%m-%d')
    frame['future_date'] = pd.to_datetime(frame.future_date, errors='raise').dt.strftime('%Y-%m-%d')
    if not ((pd.to_datetime(frame.future_date)-pd.to_datetime(frame.date)).dt.days == 3).all():
        raise ValueError('Expected future_date to be three days after date')
    if (frame['samples'] < 0).any(): raise ValueError('Negative quality sample counts')
    return frame


def run(data='data/processed/raw_paired_dataset.csv', out='artifacts/v4', backend='tensorflow',
        epochs=60, seed=42, batch_size=128):
    # Must be set before importing keras. Do not silently claim TensorFlow with torch backend.
    if 'keras' in __import__('sys').modules and os.environ.get('KERAS_BACKEND', backend) != backend:
        raise RuntimeError('Keras already initialized with another backend; run in a new process')
    os.environ['KERAS_BACKEND'] = backend
    try:
        import keras
    except Exception as ex:
        raise RuntimeError(f'Keras with backend {backend} unavailable. Install requirements-tensorflow.txt for tensorflow: {ex}') from ex
    if keras.backend.backend() != backend:
        raise RuntimeError(f'Requested {backend}, actual {keras.backend.backend()}')
    if backend == 'tensorflow':
        import tensorflow as tf
        framework_version = tf.__version__
    else:
        framework_version = keras.__version__
    keras.utils.set_random_seed(seed)
    random.seed(seed); np.random.seed(seed)
    data = Path(data); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df=validate_data(data)
    tr,va,te=partition(df)
    sha=hashlib.sha256(data.read_bytes()).hexdigest()
    # Distinct date-level vectors: records from Jan 15/16 may be identical.
    date_fingerprints={}
    for date,part in va.groupby('date'):
        ordered = part[BASIC+QUALITY+TARGET].sort_values(['x','y']).to_numpy(dtype='float64')
        date_fingerprints[str(date)] = hashlib.sha256(ordered.tobytes()).hexdigest()
    duplicate_date_groups={}
    for day,fp in date_fingerprints.items():duplicate_date_groups.setdefault(fp,[]).append(day)
    duplicate_date_groups=[v for v in duplicate_date_groups.values() if len(v)>1]
    ytr=tr[TARGET].to_numpy(dtype='float32'); yva=va[TARGET].to_numpy(dtype='float32')
    yt=te[TARGET].to_numpy(dtype='float32')
    candidates=[]
    models={}
    def record(name, features, pred, kind, config):
        scores=metrics(yva, pred)
        errs=np.linalg.norm(yva-pred,axis=1)
        daily=[{'date':str(day),'n':len(idx),'mve':float(errs[idx].mean())} for day,idx in va.groupby('date').indices.items()]
        candidates.append({'name':name,'type':kind,'features':features,'config':config,'validation':scores,'per_date':daily})
    record('persistence',['u_now','v_now'],va[['u_now','v_now']].to_numpy(), 'persistence',{})
    for name,feat in [('ridge_basic',BASIC),('ridge_plus_samples',BASIC+['samples'])]:
        model=make_pipeline(StandardScaler(),Ridge(alpha=1.0))
        model.fit(tr[feat], ytr)
        models[name]={'model':model,'features':feat,'kind':'sklearn_pipeline'}
        record(name, feat, model.predict(va[feat]),'sklearn_pipeline',{'alpha':1.0})
    for name,feat,width,drop in [('keras_basic',BASIC,32,0.0),('keras_quality',BASIC+QUALITY,64,0.2)]:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        scaler=StandardScaler().fit(tr[feat])
        xtr=scaler.transform(tr[feat]).astype('float32'); xva=scaler.transform(va[feat]).astype('float32')
        model=keras.Sequential([keras.layers.Input(shape=(len(feat),)),keras.layers.Dense(width,activation='relu'),
                keras.layers.Dropout(drop),keras.layers.Dense(16,activation='relu'),keras.layers.Dense(2)])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),loss='mse')
        history=model.fit(xtr,ytr,validation_data=(xva,yva),epochs=epochs,batch_size=batch_size,verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True)])
        pred=model.predict(xva,verbose=0)
        filename=f'{name}.keras'; model.save(out/filename)
        prep=f'{name}_preprocessing.joblib'; joblib.dump({'scaler':scaler,'features':feat},out/prep)
        (out/f'{name}_history.json').write_text(json.dumps(history.history,indent=2))
        models[name]={'model':model,'scaler':scaler,'features':feat,'kind':'keras','filename':filename,'preprocessing':prep}
        record(name,feat,pred,'keras',{'width':width,'dropout':drop,'epochs_run':len(history.history['loss']), 'backend':backend})
    selected=min(candidates,key=lambda c:c['validation']['vector_euclidean_mae'])
    name=selected['name']
    if name=='persistence':
        pt=te[['u_now','v_now']].to_numpy()
        artifact={'type':'persistence','features':['u_now','v_now'],'version':name,'research_only':True}
    else:
        m=models[name]; feat=m['features']
        if m['kind']=='keras':
            pt=m['model'].predict(m['scaler'].transform(te[feat]).astype('float32'),verbose=0)
            artifact={'type':'keras','features':feat,'version':name,'research_only':True,
                      'keras_backend':backend,'model_file':m['filename'],'preprocessing_file':m['preprocessing']}
        else:
            pt=m['model'].predict(te[feat])
            artifact={'type':'sklearn_pipeline','features':feat,'version':name,'research_only':True,'model':m['model']}
    joblib.dump(artifact,out/'selected_model.joblib')
    test_metrics=metrics(yt,pt)
    report={'status':'RETROSPECTIVE RESEARCH ONLY; issue-time availability unverified',
            'data_sha256':sha,'data_rows':len(df),'framework':'Keras 3', 'backend':backend,
            'framework_version':framework_version,'seed':seed,'epochs_max':epochs,'batch_size':batch_size,
            'split':{k:{'rows':len(v),'dates':sorted(v.date.unique().tolist())} for k,v in [('train',tr),('validation',va),('test',te)]},
            'validation_duplicate_date_groups':duplicate_date_groups,
            'experiments':candidates,'selected_by_validation':name,'selected_test_metrics':test_metrics,
            'cautions':['Duplicate day-level validation features/labels may undermine generalization assessment',
                        'Test evaluated once only after selection; no tuning against holdout',
                        'Historical observation availability times remain unverified; not for operational forecasts',
                        'Keras torch backend does not satisfy TensorFlow primary framework requirement' if backend!='tensorflow' else 'TensorFlow backend used']}
    (out/'run_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'backend':backend,'train_rows':len(tr),'validation_rows':len(va),
                      'validation_mve':{c['name']:round(c['validation']['vector_euclidean_mae'],3) for c in candidates},
                      'selected':name,'test_mve':round(test_metrics['vector_euclidean_mae'],3),
                      'duplicate_validation_dates':duplicate_date_groups},indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/processed/raw_paired_dataset.csv')
    p.add_argument('--out',default='artifacts/v4')
    p.add_argument('--backend',choices=['tensorflow','torch'],default='tensorflow')
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    run(args.data,args.out,args.backend,args.epochs,args.seed)

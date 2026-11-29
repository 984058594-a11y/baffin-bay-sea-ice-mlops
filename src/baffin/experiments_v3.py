"""Repeatable retrospective evaluation on raw RCMS1SIM-derived paired data.

This is NOT a production forecast benchmark until product publication times are verified.
Run after raw_pipeline. The split uses a six-day span [s,s+5] per sample,
and purges overlapping source/target observation intervals across sets.
"""
import argparse
import json
from pathlib import Path
import random
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .core import metrics

BASIC = ['x','y','u_now','v_now']
QUALITY = ['samples','ccorr','wet_uncertainty','dry_uncertainty']
TARGET = ['u_future','v_future']


def partition(df):
    date = pd.to_datetime(df['date'])
    # A sample starting on s includes source window s..s+2 and label s+3..s+5.
    train = df[date <= '2026-01-09'].copy()
    val = df[(date >= '2026-01-15') & (date <= '2026-01-16')].copy()
    test = df[date >= '2026-01-24'].copy()
    for f in (train,val,test):
        if f.empty: raise ValueError('Empty temporal split; check available observation dates')
    for left,right in [(train,val),(val,test)]:
        assert pd.to_datetime(left['date']).max() + pd.Timedelta(days=5) < pd.to_datetime(right['date']).min()
    return train,val,test


def torch_train(train, val, features, width, dropout, epochs, seed):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    scaler=StandardScaler().fit(train[features].to_numpy())
    xtr=torch.tensor(scaler.transform(train[features]),dtype=torch.float32)
    xva=torch.tensor(scaler.transform(val[features]),dtype=torch.float32)
    ytr=torch.tensor(train[TARGET].to_numpy(),dtype=torch.float32)
    yva=torch.tensor(val[TARGET].to_numpy(),dtype=torch.float32)
    model=nn.Sequential(nn.Linear(len(features),width),nn.ReLU(),nn.Dropout(dropout),
                        nn.Linear(width,16),nn.ReLU(),nn.Linear(16,2))
    optim=torch.optim.Adam(model.parameters(),lr=0.001)
    best=None;best_loss=float('inf');bad=0;history=[]
    for epoch in range(epochs):
        model.train()
        # full-batch gradient is deterministic and fast for this small data
        optim.zero_grad()
        loss=((model(xtr)-ytr)**2).mean()
        loss.backward();optim.step()
        model.eval()
        with torch.no_grad(): vloss=((model(xva)-yva)**2).mean().item()
        history.append({'epoch':epoch+1,'train_mse':float(loss.item()),'validation_mse':vloss})
        if vloss<best_loss-1e-5:
            best_loss=vloss;best={k:v.detach().clone() for k,v in model.state_dict().items()};bad=0
        else:
            bad+=1
            if bad>=12:break
    model.load_state_dict(best);model.eval()
    return scaler,model,history


def predict_torch(scaler,model,frame,features):
    import torch
    with torch.no_grad():
        x=torch.tensor(scaler.transform(frame[features]),dtype=torch.float32)
        return model(x).numpy()


def run(data, out, epochs=120, seed=42, torch_enabled=True):
    random.seed(seed); np.random.seed(seed)
    path=Path(data);dest=Path(out);dest.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(path)
    required=['date','future_date']+BASIC+QUALITY+TARGET
    missing=set(required)-set(df.columns)
    if missing:raise ValueError(f'Missing columns: {missing}')
    for col in BASIC+QUALITY+TARGET:
        if not np.isfinite(pd.to_numeric(df[col],errors='coerce')).all():raise ValueError(f'Invalid values in {col}')
    if df.duplicated(['date','x','y']).any():raise ValueError('Duplicate date/grid samples')
    train,val,test=partition(df)
    runs=[];models={}
    yva=val[TARGET].to_numpy()
    def add(name,pva,params,feat,kind,model=None):
        item={'name':name,'type':kind,'features':feat,'parameters':params,'validation':metrics(yva,pva),
              'per_date_validation':[]}
        errors=np.linalg.norm(pva-yva,axis=1)
        for date,indices in val.groupby('date').indices.items():
            item['per_date_validation'].append({'date':str(date),'n':len(indices),
                                                  'mean_vector_error':float(errors[indices].mean())})
        runs.append(item)
        if model is not None:models[name]=model
    add('persistence',val[['u_now','v_now']].to_numpy(),{},['u_now','v_now'],'persistence')
    for name,features in [('ridge_basic',BASIC),('ridge_quality',BASIC+QUALITY)]:
        pipe=make_pipeline(StandardScaler(),Ridge(alpha=1.0))
        pipe.fit(train[features],train[TARGET])
        add(name,pipe.predict(val[features]),{'alpha':1.0},features,'sklearn_pipeline',pipe)
    if torch_enabled:
        for name,features,width,drop in [('torch_fnn_basic',BASIC,32,0.),
                                         ('torch_fnn_quality',BASIC+QUALITY,64,0.2)]:
            scaler,model,history=torch_train(train,val,features,width,drop,epochs,seed)
            add(name,predict_torch(scaler,model,val,features),
                {'width':width,'dropout':drop,'epochs_max':epochs,'epochs_actual':len(history),
                 'framework':'PyTorch (exploratory; NOT TensorFlow/Keras course requirement)'},
                features,'torch_fnn',(scaler,model))
            (dest/f'{name}_history.json').write_text(json.dumps(history,indent=2))
    selected=min(runs,key=lambda r:r['validation']['vector_euclidean_mae'])
    name=selected['name'];features=selected['features']
    if name=='persistence':pred=test[['u_now','v_now']].to_numpy()
    elif selected['type']=='sklearn_pipeline':pred=models[name].predict(test[features])
    else:pred=predict_torch(*models[name],test,features)
    # Holdout used only after selection.
    holdout=metrics(test[TARGET].to_numpy(),pred)
    test_out=test[['date','future_date','x','y']+TARGET].copy()
    test_out['pred_u']=pred[:,0];test_out['pred_v']=pred[:,1]
    test_out['vector_error']=np.linalg.norm(pred-test[TARGET].to_numpy(),axis=1)
    test_out.to_csv(dest/'selected_test_predictions.csv',index=False)
    if selected['type']=='sklearn_pipeline':
        joblib.dump({'type':'sklearn_pipeline','model':models[name], 'features':features,
                     'version':name,'research_only':True},dest/'selected_model.joblib')
    elif name=='persistence':
        joblib.dump({'type':'persistence','features':features,'version':name,'research_only':True},dest/'selected_model.joblib')
    else:
        import torch
        scaler,model=models[name]
        torch.save({'features':features,'width':64 if name.endswith('quality') else 32,
                    'dropout':0.2 if name.endswith('quality') else 0.,
                    'state_dict':model.state_dict(),'scaler_mean':scaler.mean_,
                    'scaler_scale':scaler.scale_,'version':name,'research_only':True},
                   dest/'selected_torch_model.pt')
    daily=test_out.groupby('date').agg(n=('vector_error','size'),vector_error=('vector_error','mean')).reset_index()
    daily.to_csv(dest/'selected_test_daily_metrics.csv',index=False)
    report={'status':'RETROSPECTIVE ONLY; NOT A VALIDATED REAL-TIME FORECAST',
            'data_path':str(path),'label':'window_start + 3 days',
            'publication_availability_verified':False,
            'data_source':'ECCC RCMS1SIM NetCDF files; raw_pipeline',
            'candidate_features_not_used_for_baseline':QUALITY,
            'split_dates':{k:{'first':v.date.min(),'last':v.date.max(),'n_rows':len(v),
                              'n_dates':int(v.date.nunique())} for k,v in [('train',train),('validation',val),('test',test)]},
            'split_embargo':'Train and validation and test observation spans [s,s+5] do not overlap',
            'experiments':runs,'selected_by_validation':name,'selected_heldout_test':holdout,
            'note':'Daily observation windows are overlapping; grid-time rows are not independent replicates. '
                   'Missing days and low-coverage windows can heavily change error estimates. '
                   'Torch FNN is exploratory; rerun final experiment in TensorFlow/Keras to meet the rubric.'}
    (dest/'experiment_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({'splits':report['split_dates'],
                      'validation_vector_errors':{r['name']:round(r['validation']['vector_euclidean_mae'],3) for r in runs},
                      'selected':name,'selected_test':holdout},indent=2))
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/processed/raw_paired_dataset.csv')
    p.add_argument('--out',default='artifacts/v3');p.add_argument('--epochs',type=int,default=120)
    p.add_argument('--no-torch',action='store_true');a=p.parse_args()
    run(a.data,a.out,a.epochs,torch_enabled=not a.no_torch)
if __name__=='__main__':main()

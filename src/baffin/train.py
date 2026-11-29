"""Reproducible baseline/Ridge/Keras experiments. No future file is used at inference."""
import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .core import FEATURES, TARGETS, load_dataset, split_by_observation_window, metrics, features_targets


def train(dataset, output, skip_keras=False, epochs=45):
    np.random.seed(42)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    df=load_dataset(dataset)
    tr,va,te=split_by_observation_window(df)
    xtr,ytr=features_targets(tr);xva,yva=features_targets(va);xte,yte=features_targets(te)
    scaler=StandardScaler().fit(xtr)
    a,b,c=[scaler.transform(x) for x in [xtr,xva,xte]]
    runs=[]
    def record(name,model,pva,pte,params):
        # Test data is NOT used to pick the candidate.
        runs.append({'name':name,'params':params,'validation':metrics(yva,pva)})
    record('persistence',None,va[['u_now','v_now']].to_numpy(),te[['u_now','v_now']].to_numpy(),{})
    ridge=Ridge(alpha=1.).fit(a,ytr)
    record('ridge',ridge,ridge.predict(b),ridge.predict(c),{'alpha':1.0})
    joblib.dump({'model':ridge,'scaler':scaler,'features':list(FEATURES)},output/'ridge.joblib')
    candidates=[(r['name'],r['validation']['vector_euclidean_mae']) for r in runs]
    keras_state='skipped'
    if not skip_keras:
        # Keras 3 supports TensorFlow, Torch and JAX backends. Prefer TF when available.
        import importlib.util
        if importlib.util.find_spec('tensorflow') is None:
            os.environ.setdefault('KERAS_BACKEND','torch')
        import keras
        keras.utils.set_random_seed(42)
        for width, drop in [(32,0.),(64,.2)]:
            model=keras.Sequential([keras.layers.Input(shape=(4,)),
                keras.layers.Dense(width,activation='relu'),
                keras.layers.Dropout(drop),keras.layers.Dense(16,activation='relu'),
                keras.layers.Dense(2)])
            model.compile(optimizer=keras.optimizers.Adam(learning_rate=.001),loss='mse',metrics=['mae'])
            model.fit(a,ytr,validation_data=(b,yva),batch_size=128,epochs=epochs,verbose=0,
                      callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=7,restore_best_weights=True)])
            name=f'keras_width{width}_drop{drop}'
            predva=model.predict(b,verbose=0);predte=model.predict(c,verbose=0)
            record(name,model,predva,predte,{'width':width,'dropout':drop,'epochs_max':epochs,'backend':keras.backend.backend()})
            model.save(output/f'{name}.keras')
            candidates.append((name,runs[-1]['validation']['vector_euclidean_mae']))
        keras_state=f'completed ({keras.backend.backend()} backend)'
    best=min(candidates,key=lambda t:t[1])[0]
    # One held-out test evaluation after model selection on validation only.
    if best=='persistence': final_pred=te[['u_now','v_now']].to_numpy()
    elif best=='ridge': final_pred=ridge.predict(c)
    else:
        import keras
        final_model=keras.models.load_model(output/f'{best}.keras')
        final_pred=final_model.predict(c,verbose=0)
    final_test_metrics=metrics(yte,final_pred)
    meta={'data_origin':'Kiruthika initial_ml_dataset.csv','dataset_path':str(dataset),
          'caveat':'RETROSPECTIVE observation pairing only; publication/issue-time leakage has NOT been verified.',
          'label_definition':'observation window beginning 3 days after feature window start',
          'window_days':3, 'features':list(FEATURES),'targets':list(TARGETS),
          'counts':{'train':len(tr),'validation':len(va),'test':len(te)},
          'dates':{'train':[str(tr.date.min().date()),str(tr.date.max().date())],
                   'validation':[str(va.date.min().date()),str(va.date.max().date())],
                   'test':[str(te.date.min().date()),str(te.date.max().date())]},
          'runs':runs,'best_validation_candidate':best,'heldout_test_for_selected_only':final_test_metrics,'keras_status':keras_state}
    (output/'evaluation.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    joblib.dump({'model':ridge,'scaler':scaler},output/'active_ridge.joblib')
    print(json.dumps({'counts':meta['counts'],'runs':[(r['name'],r['validation']['vector_euclidean_mae']) for r in runs], 'best_validation_candidate':best,'keras_status':keras_state},indent=2))
    return meta


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='data_initial_ml_dataset.csv')
    parser.add_argument('--output',default='artifacts')
    parser.add_argument('--skip-keras',action='store_true')
    parser.add_argument('--epochs',type=int,default=45)
    args=parser.parse_args();train(args.data,args.output,args.skip_keras,args.epochs)
if __name__=='__main__':main()

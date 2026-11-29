"""Optional TensorFlow/Keras experimental comparison for course compliance.

Requires `pip install tensorflow`. This has NOT been executed in the supplied environment.
Uses the same purged temporal splits and two neural architectures. Does not choose
models using held-out test. Run separately when TensorFlow is available.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .experiments_v3 import partition,BASIC,QUALITY,TARGET
from .core import metrics


def run(data, out, epochs=80):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(data)
    train,val,test=partition(df)
    ytr=train[TARGET].to_numpy(dtype='float32');yva=val[TARGET].to_numpy(dtype='float32')
    results=[]
    for name,features,width,drop in [
        ('tf_keras_basic',BASIC,32,0.),('tf_keras_quality',BASIC+QUALITY,64,0.2)]:
        scaler=StandardScaler().fit(train[features])
        xtr=scaler.transform(train[features]).astype('float32')
        xva=scaler.transform(val[features]).astype('float32')
        model=tf.keras.Sequential([tf.keras.layers.Input(shape=(len(features),)),
            tf.keras.layers.Dense(width,activation='relu'),tf.keras.layers.Dropout(drop),
            tf.keras.layers.Dense(16,activation='relu'),tf.keras.layers.Dense(2)])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss='mse')
        history=model.fit(xtr,ytr,validation_data=(xva,yva),epochs=epochs,batch_size=128,verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True)])
        pred=model.predict(xva,verbose=0)
        model.save(out/f'{name}.keras')
        import joblib
        joblib.dump({'scaler':scaler,'features':features},out/f'{name}_preprocessing.joblib')
        results.append({'name':name,'features':features,'epochs_run':len(history.history['loss']),
                        'validation':metrics(yva,pred),'framework':'TensorFlow/Keras'})
    (out/'tensorflow_experiments.json').write_text(json.dumps(results,indent=2))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/processed/raw_paired_dataset.csv')
    p.add_argument('--out',default='artifacts/tf');p.add_argument('--epochs',type=int,default=80)
    a=p.parse_args();print(json.dumps(run(a.data,a.out,a.epochs),indent=2))

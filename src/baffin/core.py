"""Data contract, leakage-aware chronological splits and regression metrics."""
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ('x', 'y', 'u_now', 'v_now')
TARGETS = ('u_future', 'v_future')
REQUIRED = ('date',) + FEATURES + TARGETS


def load_dataset(path):
    frame = pd.read_csv(path)
    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    frame['date'] = pd.to_datetime(frame['date'], errors='raise')
    if frame.empty or frame['date'].isna().any():
        raise ValueError('Empty dataset or invalid dates')
    for field in FEATURES + TARGETS:
        frame[field] = pd.to_numeric(frame[field], errors='raise')
        if not np.isfinite(frame[field].to_numpy()).all():
            raise ValueError(f'Nonfinite values in {field}')
    if frame.duplicated(['date','x','y']).any():
        raise ValueError('Duplicated date/grid keys')
    return frame.sort_values(['date','x','y']).reset_index(drop=True)


def split_by_observation_window(frame):
    """Purged 3-day windows for this historical +3-day LABEL construction.

    X window start s ends s+2; Y window start s+3 ends s+5.
    Dates chosen so ALL train label windows end before validation X starts,
    and validation labels end before test X starts.
    IMPORTANT: no publication availability proof. Retrospective demonstration only.
    """
    tr = frame[frame.date <= pd.Timestamp('2026-01-09')].copy()
    va = frame[(frame.date >= pd.Timestamp('2026-01-15')) &
               (frame.date <= pd.Timestamp('2026-01-16'))].copy()
    te = frame[frame.date >= pd.Timestamp('2026-01-24')].copy()
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError('One split is empty: adapt split dates for your dataset')
    assert tr.date.max() + pd.Timedelta(days=5) < va.date.min()
    assert va.date.max() + pd.Timedelta(days=5) < te.date.min()
    return tr, va, te


def metrics(actual, predicted):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2:
        raise ValueError('Actual and predicted must both be N×2')
    diff = p-y
    return {
        'u_mae':float(np.abs(diff[:,0]).mean()),
        'v_mae':float(np.abs(diff[:,1]).mean()),
        'component_mae':float(np.abs(diff).mean()),
        'vector_euclidean_mae':float(np.linalg.norm(diff,axis=1).mean()),
        'vector_rmse':float(np.sqrt(np.mean(np.sum(diff**2,axis=1)))),
        'n':int(len(y)),
    }


def features_targets(frame):
    return frame[list(FEATURES)].to_numpy(dtype='float32'), frame[list(TARGETS)].to_numpy(dtype='float32')

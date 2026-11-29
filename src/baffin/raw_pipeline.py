"""Build retrospective grid-time pairs from ECCC RCMS1SIM NetCDFs or ZIP archives.

Each output row has a historical observation starting on date d and a label
from an observation window starting d + horizon_days. This is NOT a validated
real-time issue-time forecasting horizon; raw product publication lags are unknown.

The default 90x110 index crop is a *verified bounding area for this study box*
on the EASE2 product used in the project, not a generic global EASE2 parser.
Checks ensure the chosen geographic region is interior to that crop.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import h5py
import numpy as np
import pandas as pd

FILENAME = re.compile(r"RCMS1SIM_(\d{8})_(\d{8})_EASE2_v1\.0(?: \(1\))?\.nc$")
QUALITY = ('samples', 'ccorr', 'wet_uncertainty', 'dry_uncertainty')
BOUNDS = (70.0, 73.0, -65.0, -60.0)
# These indices were inspected against ECCC's 2880x2880 RCMS1SIM EASE2 v1.0 grid.
Y_SLICE, X_SLICE = slice(1550, 1640), slice(1090, 1200)


def inventory(sources):
    """Return chronological source inventory, de-duplicated by start date."""
    found = {}
    duplicates = []
    for source in sources:
        p = Path(source)
        paths = list(p.rglob('*.nc')) if p.is_dir() else [p]
        for item in paths:
            if item.suffix == '.zip':
                with zipfile.ZipFile(item) as archive:
                    for member in archive.namelist():
                        if member.startswith('__MACOSX/'):
                            continue
                        match = FILENAME.fullmatch(Path(member).name)
                        if match:
                            key = match.group(1)
                            if key in found:
                                duplicates.append({'date': key, 'ignored': f'{item.name}!{member}'})
                            else:
                                found[key] = (str(item), member)
            elif item.suffix == '.nc':
                match = FILENAME.fullmatch(item.name)
                if match:
                    key = match.group(1)
                    if key in found:
                        duplicates.append({'date': key, 'ignored': str(item)})
                    else:
                        found[key] = (str(item), None)
    if not found:
        raise ValueError('No RCMS1SIM *.nc files found')
    return dict(sorted(found.items())), duplicates


@contextmanager
def local_nc(source):
    path, member = source
    if member is None:
        yield path
    else:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'source.nc'
            with zipfile.ZipFile(path) as archive, archive.open(member) as inp, dest.open('wb') as out:
                shutil.copyfileobj(inp, out)
            yield str(dest)


def read_region(source, bounds=BOUNDS):
    """Load only a bounded study region; fail if grid metadata is inconsistent."""
    with local_nc(source) as file:
        with h5py.File(file, 'r') as h:
            if h['u'].shape != (1, 2880, 2880) or h['v'].shape != (1, 2880, 2880):
                raise ValueError('Unexpected RCMS1SIM grid layout')
            lat = h['lat'][Y_SLICE, X_SLICE]
            lon = h['lon'][Y_SLICE, X_SLICE]
            region = ((lat >= bounds[0]) & (lat <= bounds[1]) &
                      (lon >= bounds[2]) & (lon <= bounds[3]))
            if not region.any():
                raise ValueError('Study region not found in configured EASE2 crop')
            if any((region[0].any(), region[-1].any(), region[:,0].any(), region[:,-1].any())):
                raise ValueError('Region meets crop boundary; widen configured slices')
            x = h['x'][X_SLICE]
            y = h['y'][Y_SLICE]
            fields = {k: h[k][0,Y_SLICE,X_SLICE] for k in ('u','v',*QUALITY)}
            valid = region & np.isfinite(fields['u']) & np.isfinite(fields['v'])
            return {'region':region,'valid':valid,'x':x,'y':y,'fields':fields,
                    'coverage_pct':round(100*int(valid.sum())/int(region.sum()),4),
                    'region_cells':int(region.sum()),'valid_cells':int(valid.sum())}


def build_dataset(sources, output_dir, horizon_days=3, min_coverage_pct=0.0):
    """Returns output paths and provenance. Quality columns are nullable candidates."""
    if horizon_days < 1:
        raise ValueError('horizon_days must be positive')
    out = Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    records, duplicates = inventory(sources)
    daily = []; matched = []; rows=[]; loaded={}; grids=None
    for day, src in records.items():
        obj=read_region(src)
        if grids is None:
            grids=(obj['x'],obj['y'],obj['region'])
        elif not (np.array_equal(grids[0],obj['x']) and
                  np.array_equal(grids[1],obj['y']) and
                  np.array_equal(grids[2],obj['region'])):
            raise ValueError('Spatial grid differs between input files')
        loaded[day]=obj
        daily.append({'date':pd.to_datetime(day).strftime('%Y-%m-%d'),
                      'region_cells':obj['region_cells'],'valid_uv':obj['valid_cells'],
                      'coverage_pct':obj['coverage_pct'],
                      'status':'LOW_COVERAGE' if obj['coverage_pct']<min_coverage_pct else 'OK'})
    for day, hist in loaded.items():
        next_day=(datetime.strptime(day,'%Y%m%d')+timedelta(days=horizon_days)).strftime('%Y%m%d')
        if next_day not in loaded:
            continue
        future=loaded[next_day]
        joint=hist['valid'] & future['valid']
        yy,xx=np.where(joint)
        matched.append({'history_start':datetime.strptime(day,'%Y%m%d').strftime('%Y-%m-%d'),
                        'future_start':datetime.strptime(next_day,'%Y%m%d').strftime('%Y-%m-%d'),
                        'paired_cells':len(xx)})
        for iy,ix in zip(yy,xx):
            row={'date':datetime.strptime(day,'%Y%m%d').strftime('%Y-%m-%d'),
                 'future_date':datetime.strptime(next_day,'%Y%m%d').strftime('%Y-%m-%d'),
                 'x':float(hist['x'][ix]),'y':float(hist['y'][iy]),
                 'u_now':float(hist['fields']['u'][iy,ix]),
                 'v_now':float(hist['fields']['v'][iy,ix]),
                 'u_future':float(future['fields']['u'][iy,ix]),
                 'v_future':float(future['fields']['v'][iy,ix])}
            for q in QUALITY:
                val=hist['fields'][q][iy,ix]
                row[q]=float(val) if np.isfinite(val) else np.nan
            rows.append(row)
    if not matched:
        raise ValueError('No source dates are horizon_days apart')
    dataset = pd.DataFrame(rows,columns=['date','future_date','x','y','u_now','v_now',
                                           'u_future','v_future',*QUALITY])
    dataset.to_csv(out/'raw_paired_dataset.csv',index=False)
    pd.DataFrame(daily).to_csv(out/'daily_coverage.csv',index=False)
    pd.DataFrame(matched).to_csv(out/'pairs.csv',index=False)
    report={'source_files':len(records),'source_start_dates':list(records),
            'duplicate_sources':duplicates,'horizon_days_observation_start_offset':horizon_days,
            'rows':len(dataset),'nonempty_pairs':int(sum(x['paired_cells']>0 for x in matched)),
            'study_bounds_lat_lon':list(BOUNDS),
            'issue_time_validated':False,
            'warning':'Historical observation pairs only. Not a real-time forecast benchmark. '
                      'Feature release dates must be checked before deployment.',
            'quality_columns':'Historical-window values only; not imputed or included in initial 4-feature model.'}
    (out/'provenance.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('sources',nargs='+',help='NetCDF files, ZIP archives, or folders with NetCDF')
    parser.add_argument('--out',default='data/processed')
    parser.add_argument('--horizon-days',type=int,default=3)
    parser.add_argument('--min-coverage-pct',type=float,default=10.0)
    args=parser.parse_args()
    print(json.dumps(build_dataset(args.sources,args.out,args.horizon_days,args.min_coverage_pct),indent=2))

if __name__=='__main__':main()

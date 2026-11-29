"""Repeatable monitoring report from independent raw-data audit CSV."""
import argparse
import json
from pathlib import Path
import pandas as pd

def check_coverage(csv,threshold=10.0):
    frame=pd.read_csv(csv)
    required={'date','coverage_pct','valid_uv'}
    if not required.issubset(frame.columns):raise ValueError('Bad coverage report schema')
    anomalies=frame[frame.coverage_pct<threshold]
    return {'source':str(csv),'minimum_coverage_pct':threshold,
            'checked_dates':len(frame),'anomaly_count':len(anomalies),
            'anomalies':anomalies[['date','coverage_pct','valid_uv']].to_dict('records'),
            'action':'flag and inspect; block affected window from downstream pairing' if len(anomalies) else 'continue'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',default='reports/daily_coverage.csv');p.add_argument('--threshold',type=float,default=10.);p.add_argument('--out',default='reports/monitoring_report.json');a=p.parse_args()
    result=check_coverage(a.csv,a.threshold);Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()

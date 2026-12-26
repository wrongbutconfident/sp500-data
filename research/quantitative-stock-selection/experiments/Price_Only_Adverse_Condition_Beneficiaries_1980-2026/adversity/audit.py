import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
for f,h in json.loads(Path('manifest.json').read_text())['frozen_inputs'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
r=pd.read_parquet('origin_results.parquet');s=pd.read_csv('sample_sizes.csv.gz');c=pd.read_csv('forward_coverage.csv');e=pd.read_csv('episodes.csv',parse_dates=['peak','trough','recovery']);d=pd.read_csv('episode_method_results.csv',parse_dates=['peak','trough','signal_origin']);l=pd.read_csv('locked_latest_rankings.csv')
assert (r.origin+r.horizon<=2026).all()
assert r.train_tail.ge(5).all()
assert (c.forward_complete<=c.eligible).all()
assert l.origin.eq(2026).all()
assert (d.signal_origin<=d.peak).all()
assert d.loc[d.test,'trough'].dt.year.le(2025).all()
for _,g in e.groupby('reference'):
 assert (g.peak.iloc[1:].to_numpy()>=g.recovery.iloc[:-1].to_numpy()).all()
assert set(pd.read_csv('locked_methods.csv').type)=={'control','conditional'}
print('PASS: frozen data checksums; future horizon boundaries; regime sample thresholds; attrition; signal timing; disjoint drawdown cycles')

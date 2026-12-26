import pandas as pd,numpy as np
from pathlib import Path
import hashlib,json
manifest=json.loads(Path('manifest.json').read_text())
for name,h in manifest['hashes'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
P=pd.read_parquet('adjusted_prices.parquet');A=pd.read_csv('source_audit.csv');H=pd.read_csv('annual_targets.csv',parse_dates=['signal_through','selection_date']);E=pd.read_csv('eligibility.csv')
r=P.pct_change(fill_method=None)
assert len(A)==93 and set(A.currency)=={'USD'}
assert (H.signal_through<H.selection_date).all()
assert np.allclose(H.groupby(['year','strategy']).target_weight.sum(),1)
assert E.selected.le(50).all() and E.max_pair_corr.dropna().le(.5+1e-12).all()
for y,g in H.groupby('year'):
 s=g[g.strategy=='selected_equal'].ticker.tolist();start=pd.Timestamp(y,1,1)
 d5=r.loc[(r.index>=start-pd.DateOffset(years=5))&(r.index<start),s]
 assert d5.notna().all().all()
 c=d5.corr().to_numpy()
 if len(s)>1:assert c[np.triu_indices(len(s),1)].max()<=.5+1e-12
 for strategy,q in g.groupby('strategy'):
  if strategy.endswith('inverse_vol'):assert np.allclose(q.annualized_vol*q.target_weight,(q.annualized_vol*q.target_weight).iloc[0])
  else:assert np.allclose(q.target_weight,1/len(q))
M=pd.read_csv('summary.csv')
for _,g in M.groupby(['period','strategy']):
 assert (g.sort_values('cost_bps').cagr.diff().dropna()<=1e-12).all()
assert (E.eligible>=E.selected).all()
D=pd.read_csv('daily_portfolio_returns.csv.gz')
assert D.groupby(['date','strategy']).size().eq(4).all()
assert D['return'].gt(-1).all()
print('PASS: input hashes, currency, dated signals, weights, correlation, size, cost monotonicity, daily series')

"""Post-run benchmark and constraint reconciliation."""
import pandas as pd,numpy as np,pathlib
o=pathlib.Path('results')
s=pd.read_csv(o/'selection.csv');h=pd.read_csv(o/'holdings.csv');a=pd.read_csv(o/'annual.csv');f=pd.read_csv(o/'forecast.csv');daily=pd.read_csv(o/'daily_returns.csv.gz',index_col=0,parse_dates=True)
assert s.strategy.nunique()==112 and len(s)==112*46
assert (s[s.corr_window!='none'].max_pair_corr<=.5+1e-12).all()
assert np.allclose(h.groupby(['strategy','year']).target_weight.sum(),1)
assert (h.groupby(['strategy','year']).size().sort_index()==s.set_index(['strategy','year']).n.sort_index()).all()
assert (f.groupby(['year','horizon']).n_stocks.nunique()==1).all()
c=pd.read_csv('../vol_run/results/annual.csv');r=a[a.strategy=='unrestricted|5y|5y'].merge(c[c.strategy=='corr_0.5'],on='year',suffixes=('_new','_old'))
# 1981 initial cash vs existing portfolio, subsequent periods should match exactly.
assert np.allclose(r[r.year>1981].return_10bps_new,r[r.year>1981].return_10bps_old,atol=1e-10)
print('PASS: 112 variants, 46 years, threshold, full weights, common forecast sample, prior 5y/5y cross-check')
for y,g in daily.groupby(daily.index.year):
 v=(1+g).prod()-1;t=a[a.year==y].set_index('strategy').return_10bps
 assert np.allclose(v,t.reindex(v.index),rtol=1e-9,atol=1e-10)
print('PASS: all daily compounded paths reconcile with annual returns')

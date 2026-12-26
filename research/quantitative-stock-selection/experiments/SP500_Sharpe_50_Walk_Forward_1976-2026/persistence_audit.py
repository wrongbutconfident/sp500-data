import pandas as pd,numpy as np
from backtest_sharpe import FIELDS,corr
s=pd.read_csv('results/signals.csv')
z=pd.read_csv('input/year_stats.csv')
c=pd.read_csv('input/calendar_rf.csv',parse_dates=['dt']);counts=c.groupby(c.dt.dt.year).size().rename('expected_next')
z=z.join(counts,on='year');z=z[z.n==z.expected_next].copy()
z['forward_vol']=np.sqrt(np.maximum((z.sum_r2-z.sum_r**2/z.n)/(z.n-1),0)*252)
q=s.merge(z[['year','ticker','forward_vol']],on=['year','ticker']);out=[]
for y,g in q.groupby('year'):
 for f in FIELDS:out.append(dict(year=y,signal=f,n=len(g),forward_vol_rank_ic=corr(g[f],g.forward_vol)))
pd.DataFrame(out).to_csv('results/forward_vol_ic_complete_year_only.csv',index=False)
sel=pd.read_csv('results/top50_signals_holdings.csv');over=[]
for k,g in sel.groupby('strategy'):
 prior=None
 for y,x in g.groupby('year'):
  now=set(x.ticker)
  if prior is not None:over.append(dict(strategy=k,year=y,overlap_count=len(now&prior),overlap_fraction=len(now&prior)/50))
  prior=now
pd.DataFrame(over).to_csv('results/top50_overlap.csv',index=False)
print('forward vol corr',pd.DataFrame(out).groupby('signal').forward_vol_rank_ic.mean())
print('top50 overlap',pd.DataFrame(over).groupby('strategy').overlap_fraction.mean())
print('rank persistence',pd.read_csv('results/signal_persistence.csv').query('year<2026').groupby('signal').rank_correlation.mean())
print('stress',pd.read_csv('results/overnight_stress.csv').query('strategy.str.endswith("_50")',engine='python').to_string(index=False))

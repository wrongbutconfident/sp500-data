"""Paired comparisons and integrity checks; predeclare 2y/10bp primary; all other configurations exploratory."""
from pathlib import Path
import pandas as pd,numpy as np,json,itertools
from run import EVENTS,MODELS,LOOKBACKS,O,I
def holm(p):
 p=np.asarray(p);o=np.argsort(p);a=np.empty(len(p));a[o]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[o]));return a
def main():
 s=pd.read_csv(O/'summary.csv');a=pd.read_csv(O/'annual.csv');e=pd.read_csv(O/'eligibility.csv',parse_dates=['date']);h=pd.read_parquet(O/'annual_holdings.parquet')
 # All selections have the maximum allowed priority count and unique stocks.
 assert (e.priority_selected==np.minimum(e.selected,e.priority_available)).all()
 assert (e.selected==np.minimum(50,e.eligible)).all()
 assert not h.duplicated(['model','lookback','date','ticker']).any()
 assert np.allclose(h.groupby(['model','lookback','date']).weight.sum(),1)
 assert np.allclose(h.groupby(['model','lookback','date']).variance_share.sum(),1)
 for k in EVENTS:
  x=e[e.model==k].set_index(['lookback','date']).priority_available
  y=e[e.model=='random_'+k].set_index(['lookback','date']).priority_available
  assert x.eq(y).all()
  if k=='event_beta':assert x.eq(e[e.model=='ordinary_annual_beta'].set_index(['lookback','date']).priority_available).all()
 control=s[(s.model=='unrestricted')&(s.lookback==2)&(s.period=='full')].set_index('cost_bps')
 prior=pd.read_csv(I/'prior_summary.csv');prior=prior[(prior.model=='SP500')&(prior.period=='full')].set_index('cost_bps')
 comp=control[['cagr','sharpe','drawdown','oneway_turnover']].join(prior[['cagr','sharpe','drawdown','oneway_turnover']],lsuffix='_new',rsuffix='_prior')
 for c in ['cagr','sharpe','drawdown','oneway_turnover']:comp[c+'_diff']=comp[c+'_new']-comp[c+'_prior']
 comp.to_csv(O/'prior_control_comparison.csv')
 p=a[(a.lookback==2)&(a.cost_bps==10)&(a.year<=2025)].pivot(index='year',columns='model',values='return_')
 rows=[]
 for k in EVENTS:
  for ref in ['unrestricted','random_'+k]:
   d=(p[k]-p[ref]).dropna();blocks=d.groupby((d.index-1981)//5).mean().to_numpy()
   obs=blocks.mean();null=np.array([np.mean(blocks*np.array(sign)) for sign in itertools.product([-1,1],repeat=len(blocks))]);pn=np.mean(abs(null)>=abs(obs)-1e-14)
   rows.append(dict(model=k,control=ref,years=len(d),mean_annual_return_lift=d.mean(),positive_years=int((d>0).sum()),blocks=len(blocks),nominal_p=pn))
 r=pd.DataFrame(rows);r['holm_p']=holm(r.nominal_p);r.to_csv(O/'primary_paired.csv',index=False)
 # Summary all horizons, costs, periods; explicit comparison not selecting best.
 full=s[(s.period=='full')&(s.cost_bps==10)&(s.lookback>0)].copy()
 u=full[full.model=='unrestricted'].set_index('lookback')
 for c in ['cagr','sharpe','drawdown','vol','oneway_turnover']:full[c+'_vs_unrestricted']=full[c]-full.lookback.map(u[c])
 full.to_csv(O/'full_10bps_comparison.csv',index=False)
 print('PRIOR MATCH\n',comp.to_string())
 print('PRIMARY 2Y 10BP\n',full[full.lookback==2][['model','cagr','sharpe','vol','drawdown','oneway_turnover']].to_string(index=False))
 print('PRIMARY PAIRED\n',r.to_string(index=False))
 print('BACKFILL\n',e[(e.lookback==2)&(e.date.dt.year<=2025)].groupby('model').agg(mean_priority=('priority_selected','mean'),years_backfilled=('backfill_selected',lambda x:(x>0).sum()),mean_available=('priority_available','mean')).to_string())
if __name__=='__main__':main()

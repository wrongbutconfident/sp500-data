from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
P=Path('.')
S=pd.concat([pd.read_parquet(p) for p in P.glob('*_stock.parquet')],ignore_index=True)
R=pd.concat([pd.read_parquet(p) for p in P.glob('*_pair.parquet')],ignore_index=True)
R['phase_lift']=R.phase_alignment-R.phase_null
R['cancel_ic_lift']=R.cancel_ic-R.raw_corr_cancel_ic
R['top_cancel_lift']=R.top_cancel-R.raw_top_cancel
keys=['universe','lookback','horizon','mode','estimator','band']
def adjust(p,by=False):
 a=np.asarray(p,float);ok=np.isfinite(a);x=a[ok];m=len(x);o=np.argsort(x);z=x[o]*m/np.arange(1,m+1)
 if by:z*=np.sum(1/np.arange(1,m+1))
 z=np.minimum.accumulate(z[::-1])[::-1];out=np.full(len(a),np.nan);out[np.flatnonzero(ok)[o]]=np.minimum(1,z);return out
def summary(df,fields,kind):
 out=[]
 for split,a in [('development',df[df.origin+df.horizon<=2011]),('reused_test',df[df.origin>=2011]),('full',df)]:
  g=a.groupby(keys,sort=False)
  means=g[['n']+fields].mean();means['origins']=g.size();means=means.reset_index();means['split']=split
  out.append(means)
 return pd.concat(out,ignore_index=True)
stockfields=['ic_or_similarity','ic_raw_vol_or_null','shape_lift','n_bands']
pairfields=[c for c in R if c not in keys+['origin','n']]
SS=summary(S,stockfields,'stock');RR=summary(R,pairfields,'pair')
SS.to_csv('stock_summary.csv',index=False);RR.to_csv('pair_summary.csv',index=False)
# Inferential checks on annual-origin summaries, not pair observations. Non-overlapping
# future blocks at each horizon; overlapping historical windows still limit effective independence.
checks=[]
for name,d,fields in [('stock',S,['ic_or_similarity','shape_lift']),('pair',R,['cov_ic','corr_ic','coherence_ic','phase_lift','cancel_ic','cancel_ic_lift','top_cancel_lift'])]:
 a=d[(d.universe=='SP500')&(d.origin>=2011)&((d.origin-2011)%d.horizon==0)]
 for field in fields:
  z=a
  if name=='stock' and field=='ic_or_similarity':z=z[z.band!='shape']
  if name=='stock' and field=='shape_lift':z=z[z.band=='shape']
  if name=='pair' and field=='phase_lift':z=z[z.estimator!='ordinary']
  g=z.groupby(keys)[field].agg(['count','mean','std']).reset_index()
  g=g[g['count']>=3];g['se']=g['std']/np.sqrt(g['count']);crit=t.ppf(.975,g['count']-1)
  g['lo95']=g['mean']-crit*g.se;g['hi95']=g['mean']+crit*g.se;g['p']=2*t.sf(np.abs(g['mean']/g.se),g['count']-1);g['metric']=field;g['kind']=name
  checks.append(g)
C=pd.concat(checks,ignore_index=True);C['q_BH']=adjust(C.p);C['q_BY']=adjust(C.p,True);C.to_csv('uncertainty_multiple_testing.csv',index=False)
# Development chosen configurations: single metric, common target. Require each horizon 5 origins.
# No holdout optimization, only rank by average horizon. Ordinary controls are reported irrespective of lock.
locks=[]
for field,table in [('cancel_ic',RR),('cancel_ic_lift',RR),('phase_lift',RR),('coherence_ic',RR),('corr_ic',RR)]:
 d=table[(table.universe=='SP500')&(table.split=='development')&(table.origins>=5)&(table.estimator!='ordinary')]
 k=['lookback','mode','estimator','band']
 z=d.groupby(k)[field].agg(['mean','count']).reset_index();z=z[z['count']==3].sort_values('mean',ascending=False)
 if len(z):
  locks.extend([dict(z.iloc[0],criterion=field,lock='best_dev'),dict(z.iloc[-1],criterion=field,lock='worst_dev')])
L=pd.DataFrame(locks);L.to_csv('development_locks.csv',index=False);RR.merge(L,on=['lookback','mode','estimator','band']).to_csv('locked_pair_results.csv',index=False)
COV=pd.concat([pd.read_csv(p) for p in P.glob('*_coverage.csv')]);COV.to_csv('coverage.csv',index=False)
print('ROWS',len(S),len(R),'coverage rows',len(COV),'BY discoveries',int((C.q_BY<.05).sum()),'tests',len(C),flush=True)
# compact common comparison 5y historical 1y/3y/5y future for all modes
a=RR[(RR.universe=='SP500')&(RR.split=='reused_test')&(RR.lookback==5)&(RR['mode']=='raw_return')]
print(a[['horizon','estimator','band','corr_ic','coherence_ic','phase_lift','cancel_ic','raw_corr_cancel_ic','top_cancel','raw_top_cancel']].round(3).to_string(index=False))
print('LOCKS\n',L.to_string(index=False))

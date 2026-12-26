"""Holdout examples, no method selection. Per-lookback eligibility to include younger OR."""
import pandas as pd,numpy as np
from scipy.stats import rankdata
R=pd.read_parquet('world_returns.parquet')
B=pd.read_parquet('benchmark_returns.parquet')
names=['CALM','RGLD','FNV','WPM','OR']
# Use same aggregate/stats definitions, without executing main program.
src=open('experiment.py').read();exec(src[src.index('def aggregate'):src.index('def evaluate')])
out=[]
for ref in ['cap','equal']:
 bars={f:aggregate(pd.concat([B[ref].rename('__market__'),R[names]],axis=1),f) for f in ['D','W','M','Q','Y']}
 for year in range(1980,2027):
  end=pd.Timestamp(year,1,1)
  for L in [2,3,5,10]:
   begin=pd.Timestamp(year-L,1,1)
   h=R.loc[(R.index>=begin)&(R.index<end),names]
   if len(h)<L*240 or not B[ref].reindex(h.index).notna().all():continue
   good=h.notna().all()&h.std().gt(0)
   for f,z in bars.items():
    p=z.loc[(z.index>=begin)&(z.index<end)]
    x=p[names].to_numpy();m=p['__market__'].to_numpy()
    for q in [.05,.1,.2,.5,1.]:
     s,n,se=stats(x,m,q);j=tail_indices(m,q) if q<1 else np.flatnonzero(np.isfinite(m))
     for i,t in enumerate(names):
      if good[t] and n:
       out.append((ref,year,L,f,q,t,n,s[0,i],s[1,i],-s[2,i],-s[3,i],-s[4,i],se[i],(x[j,i]>0).mean(),n>=5))
D=pd.DataFrame(out,columns=['reference','origin','lookback','frequency','q','ticker','n','abs','excess','beta','corr','cov','mean_se','positive_fraction','supported'])
D.to_csv('diagnostic_profiles.csv.gz',compression='gzip',index=False)
print(D[(D.origin==2026)&(D.lookback==5)&(D.frequency.isin(['D','W','M']))&(D.q==.2)&(D.reference=='cap')].to_string(index=False))

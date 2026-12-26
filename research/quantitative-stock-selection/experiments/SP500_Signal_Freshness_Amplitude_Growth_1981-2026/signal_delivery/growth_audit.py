"""Verify trailing rank signal's predictive persistence on each January roster.
Uses observed future annual percentiles only for evaluation, never for selection.
"""
import sys,pathlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr
p=pathlib.Path(sys.argv[1]);o=pathlib.Path(sys.argv[2]);x=pd.read_csv(p,usecols=['year','ticker','universe','provisional','percentile','annual_return']);x=x[(x.year<=2025)&(~x.provisional)&(x.universe=='beginning_of_year')].dropna(subset=['percentile'])
rows=[];dec=[]
for year in range(1981,2026):
 z=x[x.year.between(year-10,year-1)].groupby('ticker').percentile.agg(['mean','count']).query('count>=5').reset_index();f=x[x.year==year].merge(z,on='ticker').sort_values(['mean','ticker'],ascending=[False,True]);n=len(f)
 g=f.iloc[:(n+1)//2];b=f.iloc[(n+1)//2:];rows.append((year,n,spearmanr(f['mean'],f.percentile).statistic,g.percentile.mean(),b.percentile.mean(),g.annual_return.mean(),b.annual_return.mean()))
 for d,v in enumerate(np.array_split(np.arange(n),10),1):
  t=f.iloc[v];dec.append((year,d,len(t),t['mean'].mean(),t.percentile.mean(),t.annual_return.mean()))
pd.DataFrame(rows,columns=['year','n','rank_ic','top_half_next_percentile','bottom_half_next_percentile','top_half_next_arithmetic_return','bottom_half_next_arithmetic_return']).to_csv(o/'growth_rank_persistence.csv',index=False)
pd.DataFrame(dec,columns=['year','prior_rank_decile','n','prior_mean_percentile','next_percentile','next_arithmetic_return']).to_csv(o/'growth_rank_deciles.csv',index=False)
print(pd.DataFrame(rows,columns=['year','n','rank_ic','top_half_next_percentile','bottom_half_next_percentile','top_half_next_arithmetic_return','bottom_half_next_arithmetic_return']).mean())

# All growth horizons compared on SAME current-year observed roster, complete prior ten-year history
# (minimum five ten-year observations AND every recent-year observation for all shorter windows).
fresh=[]
for year in range(1981,2026):
 f=x[x.year==year][['ticker','percentile','annual_return']].rename(columns={'percentile':'future_rank'})
 for w in [1,3,5,10]:
  z=x[x.year.between(year-w,year-1)].groupby('ticker').percentile.agg(['mean','count']);z=z[z['count']>= (w if w<10 else 5)].reset_index()[['ticker','mean']].rename(columns={'mean':f'p{w}'})
  f=f.merge(z,on='ticker')
 for w in [1,3,5,10]:
  z=f.sort_values([f'p{w}','ticker'],ascending=[False,True]);n=len(z);top=z.iloc[:(n+1)//2];bottom=z.iloc[(n+1)//2:]
  fresh.append((year,w,n,spearmanr(z[f'p{w}'],z.future_rank).statistic,top.future_rank.mean(),bottom.future_rank.mean(),top.annual_return.mean(),bottom.annual_return.mean()))
ft=pd.DataFrame(fresh,columns=['year','growth_lookback_years','n_common','rank_ic','top_half_next_percentile','bottom_half_next_percentile','top_half_next_arithmetic_return','bottom_half_next_arithmetic_return']);ft.to_csv(o/'growth_freshness_common.csv',index=False);print(ft.groupby('growth_lookback_years').mean(numeric_only=True).to_string())

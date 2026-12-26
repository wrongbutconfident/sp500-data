"""Predeclared 21-day hypotheses; year-clustered descriptive comparisons and block sign flip."""
from experiment import O,PRIMARY,METHODS,spearman
import numpy as np,pandas as pd,itertools
def block_test(series):
 # Years 2011–25, fixed 3-year blocks; equal weight per block.
 v=series.groupby((series.index-2011)//3).mean().dropna().to_numpy()
 if len(v)<4:return len(v),np.nan,np.nan
 obs=v.mean()
 null=np.array([np.mean(v*np.array(s)) for s in itertools.product([-1,1],repeat=len(v))])
 return len(v),obs,np.mean(abs(null)>=abs(obs)-1e-14)
def holm(p):
 out=np.full(len(p),np.nan);i=np.flatnonzero(np.isfinite(p));j=i[np.argsort(p[i])];v=np.maximum.accumulate((len(p)-np.arange(len(j)))*p[j]);out[j]=np.minimum(1,v);return out
def main():
 e=pd.read_csv(O/'events.csv');s=pd.read_csv(O/'prediction_events.csv');l=pd.read_parquet(O/'event_ledger.parquet')
 # Correlation resistance is a separate secondary target, not the directional-return target.
 corr=[]
 for eid,g in l[l.common].groupby('event_id'):
  for method in METHODS:
   corr.append((eid,method,spearman(g[method],-g.event_correlation)))
 s=s.merge(pd.DataFrame(corr,columns=['event_id','method','event_corr_ic']),on=['event_id','method'],how='left')
 s.to_csv(O/'prediction_events_with_corr.csv',index=False)
 s['split']=np.where(s.year<=2010,'development',np.where(s.year<=2025,'reused_test','provisional'))
 e['split']=np.where(e.year<=2010,'development',np.where(e.year<=2025,'reused_test','provisional'))
 e.groupby(['split','scope','window','direction']).agg(events=('event_id','size'),mean_breadth=('breadth','mean'),mean_corr=('pairwise_corr','mean'),mean_log_return=('market_log_return','mean'),group_n=('group_n','mean'),complete_n=('complete_event_n','mean')).reset_index().to_csv(O/'event_summary.csv',index=False)
 cols=['ic','residual_ic','loo_ic','event_corr_ic','top_resistance','top_return','all_return','top_residual','n_scored','n_observed','top_n','top_observed']
 y=s.groupby(['split','scope','window','direction','method','year'])[cols].mean().reset_index()
 y.to_csv(O/'yearly_scores.csv',index=False)
 summary=y.groupby(['split','scope','window','direction','method'])[cols].mean().reset_index()
 counts=s.groupby(['split','scope','window','direction','method']).agg(events=('ic','count'),years=('year','nunique')).reset_index()
 summary=summary.merge(counts);summary.to_csv(O/'prediction_summary.csv',index=False)
 test=y[(y.split=='reused_test')&(y.window==PRIMARY)]
 rows=[]
 for scope in ['market','subset']:
  for direction in [-1,1]:
   q=test[(test.scope==scope)&(test.direction==direction)].pivot(index='year',columns='method',values='ic')
   diff=(q['history']-q['beta']).dropna() if {'history','beta'}<=set(q.columns) else pd.Series(dtype=float)
   blocks,lift,p=block_test(diff)
   rows.append(dict(scope=scope,direction=direction,years=len(diff),year_mean_lift=diff.mean(),blocks=blocks,block_mean_lift=lift,nominal_p=p))
 out=pd.DataFrame(rows);out['holm_p']=holm(out.nominal_p.to_numpy());out.to_csv(O/'primary_comparisons.csv',index=False)
 # descriptive diagnostic, no selection, no external World panel or retroactively chosen names.
 names='AZO ORLY WMT TJX ROST CALM RGLD FNV ROL SNPS CDNS HEI TDG TPL LLY NVO LIN'.split()
 a=l[(l.scope=='market')&(l.window==PRIMARY)&(l.ticker.isin(names))&(l.end.dt.year<=2025)].copy()
 a['positive']=a.stock_log_return.gt(0).where(a.stock_log_return.notna());a['resistant']=a.resistance.gt(0).where(a.resistance.notna())
 a.groupby(['ticker','direction']).agg(events=('event_id','size'),observed=('stock_log_return','count'),mean_log_return=('stock_log_return','mean'),median_log_return=('stock_log_return','median'),positive_fraction=('positive','mean'),resistant_fraction=('resistant','mean'),mean_residual_resistance=('residual_resistance','mean')).reset_index().to_csv(O/'candidate_diagnostics.csv',index=False)
 a.to_csv(O/'candidate_event_ledger.csv',index=False)
 print('PRIMARY\n',out.to_string(index=False))
 print('HOLDOUT 21-DAY\n',summary[(summary.split=='reused_test')&(summary.window==21)][['scope','direction','method','events','years','ic','top_return','n_observed']].to_string(index=False))
if __name__=='__main__':main()

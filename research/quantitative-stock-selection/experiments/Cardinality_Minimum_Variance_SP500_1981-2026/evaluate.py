"""Matched paired comparisons, predicted/realized risk, concentration and integrity checks."""
from pathlib import Path
import numpy as np,pandas as pd,itertools,json
H=Path(__file__).resolve().parent;O=H/'results';root=H.parent
def holm(p):
 p=np.asarray(p);i=np.argsort(p);a=np.empty(len(p));a[i]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[i]));return a
def block_p(d):
 z=d.groupby((d.index-1981)//3).mean().to_numpy();obs=z.mean()
 null=np.array([np.mean(z*np.array(s)) for s in itertools.product([-1,1],repeat=len(z))]);return np.mean(abs(null)>=abs(obs)-1e-14)
def main():
 s=pd.read_csv(O/'summary.csv');p=pd.read_parquet(O/'daily_net_returns.parquet');d=pd.read_csv(O/'selection_diagnostics.csv',parse_dates=['date','origin']);h=pd.read_parquet(O/'annual_holdings.parquet');prev=pd.read_csv(root/'priority/results/summary.csv')
 assert not h.duplicated(['model','lookback','date','ticker']).any();assert np.allclose(h.groupby(['model','lookback','date']).weight.sum(),1)
 assert (d.origin<d.date).all() and (d.selected<=d.eligible).all();assert (d.lower_bound<=d.variance+1e-9).all()
 assert np.allclose(d[d.model=='ew50'].selected,50)
 prior=s[(s.model=='ew50')&(s.period=='full')].merge(prev[(prev.model=='unrestricted')&(prev.period=='full')],on=['lookback','cost_bps','period'],suffixes=('_new','_old'))
 for k in ['cagr','sharpe','drawdown','oneway_turnover','vol']:
  prior[k+'_diff']=prior[k+'_new']-prior[k+'_old'];assert np.allclose(prior[k+'_diff'],0,atol=1e-10),k
 assert len(prior)==12
 oldpaths=np.load(root/'priority/results/daily_paths.npz');newpaths=np.load(O/'daily_paths.npz')
 assert np.array_equal(oldpaths['dates'],newpaths['dates']) and np.array_equal(oldpaths['fields'],newpaths['fields'])
 for lb in [2,3,5]:assert np.array_equal(oldpaths[f'unrestricted__{lb}'],newpaths[f'ew50__{lb}'])
 prior[['lookback','cost_bps']+[k+'_diff' for k in ['cagr','sharpe','drawdown','oneway_turnover','vol']]].to_csv(O/'prior_control_comparison.csv',index=False)
 p=p[p.index.year<=2025];annual=p.groupby(p.index.year).std()*np.sqrt(252);annual.to_csv(O/'annual_realized_vol.csv')
 models=d.model.unique().tolist();pairs=[(m,'ew50') for m in models if m!='ew50']
 rows=[]
 for m,b in pairs:
  dif=annual[f'{b}__2__10']-annual[f'{m}__2__10'];rows.append(dict(model=m,baseline=b,years=len(dif),annual_vol_reduction=dif.mean(),positive_years=int((dif>0).sum()),nominal_p=block_p(dif)))
 q=pd.DataFrame(rows);q['holm_p']=holm(q.nominal_p);q.to_csv(O/'primary_paired.csv',index=False)
 for c in ['annual_realized_vol','relative_risk_error']:d[c]=np.nan
 for idx,row in d[d.year<=2025].iterrows():
  v=annual.loc[row.year,f'{row.model}__{row.lookback}__10'];d.loc[idx,'annual_realized_vol']=v;d.loc[idx,'relative_risk_error']=v/row.predicted_vol-1
 d.to_csv(O/'predicted_vs_realized.csv',index=False)
 dd=d[d.year<=2025].copy();dd['abs_error']=(dd.predicted_vol-dd.annual_realized_vol).abs()
 sums=dd.groupby(['lookback','model']).agg(years=('year','size'),mean_selected=('selected','mean'),min_selected=('selected','min'),max_selected=('selected','max'),median_effective_n=('effective_n','median'),mean_max_weight=('max_weight','mean'),mean_predicted_vol=('predicted_vol','mean'),mean_realized_vol=('annual_realized_vol','mean'),mean_abs_vol_error=('abs_error','mean'),median_gap=('gap','median'),max_gap=('gap','max')).reset_index()
 sums.to_csv(O/'size_summary.csv',index=False)
 full=s[(s.period=='full')&(s.cost_bps==10)&(s.lookback>0)].merge(sums,on=['lookback','model']);full.to_csv(O/'comparison_10bps.csv',index=False)
 m=pd.read_csv(root/'volatility_response/results/market_volatility.csv',parse_dates=['month_end']).set_index('month_end').market_vol;m.index=m.index.to_period('M');state=m>m.shift(1).rolling(60,min_periods=36).quantile(.8);stress=state.reindex(p.index.to_period('M')).fillna(False).to_numpy()
 rr=[]
 for lb in sorted(d.lookback.unique()):
  for k in models:
   x=p[f'{k}__{lb}__10']
   for label,mask in [('stress',stress),('nonstress',~stress)]:
    z=x[mask];rr.append(dict(lookback=lb,model=k,state=label,days=len(z),annualized_vol=z.std()*np.sqrt(252),mean_daily_return=z.mean(),worst_day=z.min()))
 pd.DataFrame(rr).to_csv(O/'stress_diagnostics.csv',index=False)
 (O/'integrity.json').write_text(json.dumps(dict(unique_holdings=True,weights=True,prior_control_exact=True,prior_daily_all_fields_exact=True,lower_bound_not_above_incumbent=True,origin_lag=True,primary_tests=len(q),selections=len(d),holdings=len(h)),indent=2)+'\n')
 print(full[full.lookback==2][['model','cagr','vol','sharpe','drawdown','oneway_turnover','mean_selected','median_effective_n','mean_predicted_vol','mean_realized_vol','median_gap']].to_string(index=False));print(q.to_string(index=False));print(full[['lookback','model','cagr','vol','sharpe','drawdown','mean_selected','median_effective_n','mean_predicted_vol','mean_realized_vol']].to_string(index=False))
if __name__=='__main__':main()

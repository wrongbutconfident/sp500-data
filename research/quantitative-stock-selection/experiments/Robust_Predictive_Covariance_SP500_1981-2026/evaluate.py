"""Matched evaluation and integrity tests, no parameter selection."""
from experiment import *
import itertools
def holm(p):
 p=np.asarray(p);i=np.argsort(p);a=np.empty(len(p));a[i]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[i]));return a
def block_p(d):
 z=d.groupby((d.index-1981)//3).mean().to_numpy();obs=z.mean()
 null=np.array([np.mean(z*np.array(s)) for s in itertools.product([-1,1],repeat=len(z))]);return np.mean(abs(null)>=abs(obs)-1e-14)
def main():
 s=pd.read_csv(O/'summary.csv');p=pd.read_parquet(O/'daily_net_returns.parquet');d=pd.read_csv(O/'risk_diagnostics.csv',parse_dates=['date','origin']);h=pd.read_parquet(O/'annual_holdings.parquet');prior=pd.read_csv(ROOT/'priority/results/summary.csv')
 assert not h.duplicated(['model','lookback','date','ticker']).any();assert np.allclose(h.groupby(['model','lookback','date']).weight.sum(),1);assert (d.origin<d.date).all();assert (d.selected==np.minimum(50,d.eligible)).all()
 comp=s[(s.model=='historical')&(s.period=='full')].merge(prior[(prior.model=='unrestricted')&(prior.period=='full')],on=['lookback','cost_bps','period'],suffixes=('_new','_prior'))
 for k in ['cagr','sharpe','drawdown','oneway_turnover','vol']:
  comp[k+'_diff']=comp[k+'_new']-comp[k+'_prior'];assert np.allclose(comp[k+'_diff'],0,atol=1e-10),k
 comp[['lookback','cost_bps']+[k+'_diff' for k in ['cagr','sharpe','drawdown','oneway_turnover','vol']]].to_csv(O/'prior_control_comparison.csv',index=False)
 z=d.pivot(index=['lookback','date'],columns='model',values='scenario_worst')
 assert (z.scenario_max<=z[['historical','scenario_normal','scenario_high','scenario_mean']].min(axis=1)+1e-8).all()
 z=d.pivot(index=['lookback','date'],columns='model',values='normalized_worst')
 assert (z.scenario_balanced<=z[['historical','scenario_normal','scenario_high','scenario_mean']].min(axis=1)+1e-8).all()
 # Annualized observed daily portfolio volatility per calendar year (net returns).
 p=p[p.index.year<=2025];annual=p.groupby(p.index.year).std()*np.sqrt(252);annual.to_csv(O/'annual_realized_vol.csv')
 rows=[]
 for k in MODELS[1:]:
  dif=annual['historical__2__10']-annual[f'{k}__2__10'];rows.append(dict(model=k,years=len(dif),annual_vol_reduction=dif.mean(),positive_years=int((dif>0).sum()),nominal_p=block_p(dif)))
 q=pd.DataFrame(rows);q['holm_p']=holm(q.nominal_p);q.to_csv(O/'primary_paired.csv',index=False)
 # Same monthly market stress definition as preceding VRI study: prior 60-month quantile; realized target classification only.
 m=pd.read_csv(ROOT/'volatility_response/results/market_volatility.csv',parse_dates=['month_end']).set_index('month_end').market_vol
 m.index=m.index.to_period('M');state=m>m.shift(1).rolling(60,min_periods=36).quantile(.8)
 stress=state.reindex(p.index.to_period('M')).fillna(False).to_numpy()
 rr=[]
 for lb in LOOKBACKS:
  for k in MODELS:
   x=p[f'{k}__{lb}__10']
   for label,mask in [('stress',stress),('nonstress',~stress)]:
    z=x[mask];rr.append(dict(lookback=lb,model=k,state=label,days=len(z),annualized_vol=z.std()*np.sqrt(252),mean_daily_return=z.mean(),negative_fraction=(z<0).mean(),worst_day=z.min()))
 pd.DataFrame(rr).to_csv(O/'stress_diagnostics.csv',index=False)
 f=pd.read_csv(O/'matrix_predictions.csv');f.groupby(['model','lookback']).agg(years=('year','nunique'),mean_n=('n','mean'),cov_ic=('cov_ic','mean'),cov_mae=('cov_mae','mean'),vol_ic=('vol_ic','mean'),vol_mae=('vol_mae','mean')).to_csv(O/'matrix_prediction_summary.csv')
 full=s[(s.period=='full')&(s.cost_bps==10)&(s.lookback>0)].copy();full.to_csv(O/'comparison_10bps.csv',index=False)
 print('PRIMARY 2Y\n',full[full.lookback==2][['model','cagr','vol','sharpe','drawdown','oneway_turnover']].to_string(index=False))
 print('PAIRED\n',q.to_string(index=False))
 print('MATRIX FORECAST\n',pd.read_csv(O/'matrix_prediction_summary.csv').query('lookback==2').to_string(index=False))
 (O/'integrity.json').write_text(json.dumps(dict(unique_holdings=True,weights=True,prior_exact=True,robust_dominates_seeds=True,primary_tests=len(q),rows=len(d),holdings=len(h),selection_dates=int(d.date.nunique())),indent=2)+'\n')
if __name__=='__main__':main()

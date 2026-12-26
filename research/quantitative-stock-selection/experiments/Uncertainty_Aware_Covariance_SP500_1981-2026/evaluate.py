"""Predeclared comparisons, calibration and optimization diagnostics."""
from pathlib import Path
import numpy as np,pandas as pd,json,itertools
H=Path(__file__).resolve().parent;O=H/'results';root=H.parent
def holm(p):
 p=np.asarray(p);i=np.argsort(p);a=np.empty(len(p));a[i]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[i]));return a
def block_p(d):
 z=d.groupby((d.index-1981)//3).mean().to_numpy();obs=z.mean()
 null=np.array([np.mean(z*np.array(s)) for s in itertools.product([-1,1],repeat=len(z))]);return np.mean(abs(null)>=abs(obs)-1e-14)
def main():
 s=pd.read_csv(O/'summary.csv');p=pd.read_parquet(O/'daily_net_returns.parquet');d=pd.read_csv(O/'certificates.csv',parse_dates=['origin']);h=pd.read_parquet(O/'annual_holdings.parquet')
 assert not h.duplicated(['model','lookback','date','ticker']).any();assert np.allclose(h.groupby(['model','lookback','date']).weight.sum(),1)
 assert (d.origin.dt.year<d.year).all() and (d.selected==np.minimum(d.eligible,50)).all();assert (d.lower_bound<=d.objective+1e-9).all()
 assert (d.cal_years<=np.minimum(10,d.year-1981)).all()
 prior=pd.read_csv(root/'robust_risk/results/summary.csv')
 comp=s[(s.model.isin(['historical','monthly_corr']))&(s.period=='full')].merge(prior[prior.period=='full'],on=['model','lookback','cost_bps','period'],suffixes=('_new','_prior'))
 for k in ['cagr','sharpe','drawdown','oneway_turnover','vol']:
  comp[k+'_diff']=comp[k+'_new']-comp[k+'_prior'];assert np.allclose(comp[k+'_diff'],0,atol=1e-10),k
 assert len(comp)==24
 comp[['model','lookback','cost_bps']+[k+'_diff' for k in ['cagr','sharpe','drawdown','oneway_turnover','vol']]].to_csv(O/'prior_control_comparison.csv',index=False)
 p=p[p.index.year<=2025];annual=p.groupby(p.index.year).std()*np.sqrt(252);annual.to_csv(O/'annual_realized_vol.csv')
 models=d.model.unique().tolist();pairs=[(m,'historical') for m in models if m!='historical']+[(f'{m}_{l}',f'{m}_mean') for m in ['bootstrap','calibrated'] for l in ['sd05','sd1']]
 rows=[]
 for m,b in pairs:
  dif=annual[f'{b}__2__10']-annual[f'{m}__2__10'];rows.append(dict(model=m,baseline=b,years=len(dif),annual_vol_reduction=dif.mean(),positive_years=int((dif>0).sum()),nominal_p=block_p(dif)))
 q=pd.DataFrame(rows);q['holm_p']=holm(q.nominal_p);q.to_csv(O/'primary_paired.csv',index=False)
 full=s[(s.period=='full')&(s.cost_bps==10)&(s.lookback>0)].copy();full.to_csv(O/'comparison_10bps.csv',index=False)
 bd=d[d.year<=2025].groupby(['lookback','model']).relative_gap.agg(['count','mean','median','max']).reset_index();bd.to_csv(O/'bound_summary.csv',index=False)
 c=pd.read_csv(O/'calibration_probes.csv');c=c.merge(d[d.model=='calibrated_mean'][['year','lookback','cal_years']],on=['year','lookback'])
 for t in ['raw','cal']:
  c[t+'_log_width']=np.log(c[t+'_high']/c[t+'_low']);c[t+'_abs_log_error']=np.abs(np.log(c[t+'_mean']/c.actual))
 # Average per year first: avoid treating overlapping stock portfolios as independent replicates.
 cols=['raw_covered','cal_covered','raw_log_width','cal_log_width','raw_abs_log_error','cal_abs_log_error']
 cy=c[c.cal_years>=5].groupby(['lookback','year'])[cols].mean().reset_index()
 cs=cy.groupby('lookback')[cols].mean();cs['years']=cy.groupby('lookback').year.nunique();cs.to_csv(O/'calibration_summary.csv')
 m=pd.read_csv(root/'volatility_response/results/market_volatility.csv',parse_dates=['month_end']).set_index('month_end').market_vol
 m.index=m.index.to_period('M');state=m>m.shift(1).rolling(60,min_periods=36).quantile(.8);stress=state.reindex(p.index.to_period('M')).fillna(False).to_numpy()
 rr=[]
 for lb in [2,3,5]:
  for k in models:
   x=p[f'{k}__{lb}__10']
   for label,mask in [('stress',stress),('nonstress',~stress)]:
    z=x[mask];rr.append(dict(lookback=lb,model=k,state=label,days=len(z),annualized_vol=z.std()*np.sqrt(252),mean_daily_return=z.mean(),worst_day=z.min()))
 pd.DataFrame(rr).to_csv(O/'stress_diagnostics.csv',index=False)
 (O/'integrity.json').write_text(json.dumps(dict(unique_holdings=True,weights=True,prior_controls_exact=True,lower_bound_not_above_incumbent=True,publication_lag=True,primary_tests=len(q),selections=len(d),holdings=len(h)),indent=2)+'\n')
 print(full[full.lookback==2][['model','cagr','vol','sharpe','drawdown','oneway_turnover']].to_string(index=False));print(q.to_string(index=False));print(bd[bd.lookback==2].to_string(index=False));print(cs.to_string())
if __name__=='__main__':main()

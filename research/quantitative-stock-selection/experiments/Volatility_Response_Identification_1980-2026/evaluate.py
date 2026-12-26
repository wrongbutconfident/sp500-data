"""Paired forecast scoring and fingerprint persistence; separate genuine and oracle estimates."""
from experiment import *
import itertools
PAIRS=[('elastic','baseline_mean60'),('arx','ar1'),('joint','baseline252'),('joint','ordinary_joint')]
MODELS=['baseline252','baseline63','baseline21','baseline_mean60','elastic','ar1','arx','beta_model','ordinary_joint','event_beta_model','joint','beta_oracle','elastic_oracle','joint_oracle']
METRICS=['elasticity','change_elasticity','rising_change','falling_change','lag_change','residual_persistence']
def holm(p):
 p=np.asarray(p);i=np.argsort(p);a=np.empty(len(p));a[i]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[i]));return a
def block_p(d):
 z=d.groupby((d.index-2011)//3).mean().to_numpy()
 if len(z)<4:return np.nan
 obs=z.mean();null=np.array([np.mean(z*np.array(s)) for s in itertools.product([-1,1],repeat=len(z))])
 return np.mean(abs(null)>=abs(obs)-1e-14)
def score(y,p):
 return dict(ic=ic(p,y),mae=np.mean(abs(y-p)),rmse=np.sqrt(np.mean((y-p)**2)),bias=np.mean(p-y))
def main():
 F=pd.read_parquet(O/'monthly_fingerprints.parquet');market=pd.read_csv(O/'market_volatility.csv',parse_dates=['month_end']).set_index('month_end').market_vol
 thresholds=market.shift(1).rolling(60,min_periods=36).quantile(.8)
 rows=[];paired=[];persist=[];cov=[]
 for target,g in F.groupby('target',sort=True):
  y=g.actual.to_numpy();A={k:g[k].to_numpy() for k in MODELS}
  common=np.isfinite(y)&np.logical_and.reduce([np.isfinite(v) for v in A.values()]);eligible=np.logical_and.reduce([np.isfinite(v) for v in A.values()])
  stress=bool(market.loc[target]>thresholds.loc[target]);meta=dict(target=target,year=target.year,month=target.month,stress=stress)
  cov.append(dict(**meta,roster=len(g),actual=int(np.isfinite(y).sum()),common_scored=int(eligible.sum()),common_observed=int(common.sum())))
  if common.sum()>=10:
   for k,v in A.items():rows.append(dict(**meta,model=k,n=int(common.sum()),**score(y[common],v[common])))
  for k,b in PAIRS:
   eligible=np.isfinite(A[k])&np.isfinite(A[b]);m=eligible&np.isfinite(y)
   if m.sum()<10:continue
   s=score(y[m],A[k][m]);r=score(y[m],A[b][m]);paired.append(dict(**meta,model=k,control=b,n=int(m.sum()),scored=int(eligible.sum()),ic=s['ic'],control_ic=r['ic'],ic_lift=s['ic']-r['ic'],mae=s['mae'],control_mae=r['mae'],mae_lift=r['mae']-s['mae']))
  if target.month==1:
   for k in METRICS:
    a=g[k].to_numpy();b=g['future_'+k].to_numpy();base=g.baseline252.to_numpy();m=np.isfinite(a)&np.isfinite(b)&np.isfinite(base)
    if m.sum()>=10:persist.append(dict(**meta,metric=k,n=int(m.sum()),ic=ic(a[m],b[m]),vol_ic=ic(base[m],b[m]),future_end=g.future_end.iloc[0]))
 P=pd.DataFrame(paired);S=pd.DataFrame(rows);C=pd.DataFrame(cov);T=pd.DataFrame(persist)
 for x,n in [(P,'paired_monthly'),(S,'common_monthly'),(C,'coverage'),(T,'persistence_origins')]:x.to_csv(O/(n+'.csv'),index=False)
 Q=P[P.year.between(2011,2025)];results=[]
 for key,g in Q.groupby(['model','control']):
  for metric in ['ic','mae']:
   c=metric+'_lift';d=g.groupby('year')[c].mean()
   results.append(dict(model=key[0],control=key[1],metric=metric,months=len(g),years=len(d),mean_observed=g.n.mean(),mean_lift=d.mean(),nominal_p=block_p(d)))
 P0=pd.DataFrame(results);P0['holm_p']=holm(P0.nominal_p.fillna(1));P0.to_csv(O/'primary.csv',index=False)
 Q=S[S.year.between(2011,2025)];parts=[]
 for label,g in [('all',Q),('stress',Q[Q.stress]),('nonstress',Q[~Q.stress])]:
  for model,z in g.groupby('model'):
   means=z.groupby('year')[['ic','mae','rmse','bias']].mean().mean()
   parts.append(dict(period=label,model=model,months=len(z),years=z.year.nunique(),mean_n=z.n.mean(),**means.to_dict()))
 S0=pd.DataFrame(parts);S0.to_csv(O/'forecast_summary.csv',index=False)
 # One January every three years: nonoverlapping subsequent 36-month labels, fully through 2025.
 T0=T[T.year.isin([2011,2014,2017,2020,2023])&(pd.to_datetime(T.future_end).dt.year<=2025)]
 T0.groupby('metric').agg(origins=('year','nunique'),mean_n=('n','mean'),ic=('ic','mean'),vol_ic=('vol_ic','mean')).to_csv(O/'persistence_summary.csv')
 # Descriptive candidate volatility fingerprints; sample membership and periods uneven.
 z=F[F.ticker.isin(['MSFT','AZO','ORLY','WMT','TJX','ROST','CALM','RGLD','FNV','ROL','SNPS','CDNS','HEI','TDG','TPL','LLY','NVO','LIN','JNJ','PG'])&F.year.between(1980,2025)]
 z=z.assign(vol=np.exp(z.baseline252),actual_vol=np.exp(z.actual))
 z.groupby('ticker').agg(months=('elasticity','count'),vol=('vol','median'),elasticity=('elasticity','median'),change_elasticity=('change_elasticity','median'),rising_change=('rising_change','median'),falling_change=('falling_change','median'),lag_change=('lag_change','median'),residual_persistence=('residual_persistence','median')).to_csv(O/'candidate_summary.csv')
 z[['origin','target','ticker','vol','actual_vol','market_vol','elasticity','change_elasticity','rising_change','falling_change','lag_change','residual_persistence','beta','corr','cov','up_beta','down_beta']].to_csv(O/'candidate_history.csv',index=False)
 print('PRIMARY\n',P0.to_string(index=False));print('COMMON\n',S0[S0.period=='all'].to_string(index=False));print('PERSISTENCE\n',pd.read_csv(O/'persistence_summary.csv').to_string(index=False))
if __name__=='__main__':main()

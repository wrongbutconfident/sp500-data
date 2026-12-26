"""Post-primary sensitivity: calibrated ordinary monthly-volatility and EWMA benchmarks."""
from experiment import *
def main():
 F=pd.read_parquet(O/'monthly_fingerprints.parquet',columns=['origin','target','year','ticker','actual','baseline252','baseline63','elastic','ordinary_joint','joint','elasticity','change_elasticity','rising_change','falling_change','lag_change','residual_persistence'])
 R=pd.read_parquet(ROOT/'coord/inputs/sp500_returns.parquet');D=R.index;X=log(1+R.to_numpy());ix={k:i for i,k in enumerate(R.columns)}
 ends=np.flatnonzero(D.to_period('M')[1:]!=D.to_period('M')[:-1]);starts=np.r_[0,ends[:-1]+1];v=[]
 for a,b in zip(starts,ends):
  z=X[a:b+1];n=np.isfinite(z).sum(0);mu=div(np.nansum(z,axis=0),n);sd=np.sqrt(div(np.nansum((z-mu)**2,axis=0),n-1)*252)
  v.append(np.where(n>=max(15,int(np.ceil(.9*(b-a+1)))),log(sd),np.nan))
 V=np.array(v);months={D[t]:j for j,t in enumerate(ends)};out=[]
 for d,g in F[F.year.between(2011,2025)].groupby('origin'):
  j=months[d];ids=[ix[k] for k in g.ticker];z=V[j-11:j+1,ids];n=np.isfinite(z).sum(0);mean=np.where(n>=9,div(np.nansum(z,axis=0),n),np.nan)
  idx=D.get_loc(d);r=X[idx-251:idx+1,ids];valid=np.isfinite(r);preds={'monthly_mean12':mean}
  for decay in [.94,.97]:
   w=decay**np.arange(251,-1,-1);var=div(np.nansum(r*r*w[:,None],axis=0),(valid*w[:,None]).sum(0));preds['ewma'+str(int(decay*100))]=np.where(valid.sum(0)>=227,log(np.sqrt(252*var)),np.nan)
  for k in ['baseline252','baseline63','elastic','ordinary_joint','joint']:preds[k]=g[k].to_numpy()
  y=g.actual.to_numpy();m=np.isfinite(y)&np.logical_and.reduce([np.isfinite(x) for x in preds.values()])
  if m.sum()<10:continue
  for k,p in preds.items():out.append(dict(origin=d,year=g.year.iloc[0],model=k,n=int(m.sum()),ic=ic(p[m],y[m]),mae=np.mean(abs(y[m]-p[m]))))
 p=pd.DataFrame(out);p.to_csv(O/'sensitivity_monthly.csv',index=False);p.groupby(['model','year'])[['ic','mae']].mean().groupby('model').mean().to_csv(O/'sensitivity_summary.csv')
 g=F[F.year<=2025];g[['elasticity','change_elasticity','rising_change','falling_change','lag_change','residual_persistence']].quantile([.1,.25,.5,.75,.9]).to_csv(O/'distribution.csv')
 print(pd.read_csv(O/'sensitivity_summary.csv').to_string(index=False))
if __name__=='__main__':main()

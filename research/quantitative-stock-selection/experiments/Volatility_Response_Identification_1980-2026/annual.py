"""Additional annual volatility forecasts; future actual market volatility is diagnostic only."""
from experiment import *
def main():
 F=pd.read_parquet(O/'monthly_fingerprints.parquet');F=F[(F.target.dt.month==1)&(F.year<=2025)]
 R=pd.read_parquet(ROOT/'coord/inputs/sp500_returns.parquet');B=pd.read_parquet(ROOT/'coord/inputs/benchmark_returns.parquet').equal
 rows=[];detail=[]
 for year,g in F.groupby('year'):
  a=R.loc[str(year),g.ticker];x=log(1+a.to_numpy());m=log(1+B.loc[str(year)].to_numpy())[:,None]
  yy,mv,*_=moments(x,m,int(np.ceil(.9*len(x))))
  # Known preceding 63 trading days of market volatility as one imperfect prior annual state forecast.
  old=log(1+B.loc[:g.origin.iloc[0]].iloc[-252:].to_numpy());mlast=np.std(old[-63:],ddof=1)*np.sqrt(252);mprior=np.std(old,ddof=1)*np.sqrt(252)
  base=g.baseline252.to_numpy();e=g.elasticity.to_numpy()
  preds={'baseline252':base,'elastic_annual':base+e*log(mlast/mprior),'elastic_annual_oracle':base+e*log(mv/mprior),'baseline63':g.baseline63.to_numpy()}
  y=log(yy);ok=np.isfinite(y)&np.logical_and.reduce([np.isfinite(v) for v in preds.values()])
  if ok.sum()<10:continue
  for k,v in preds.items():rows.append(dict(year=year,model=k,n=int(ok.sum()),ic=ic(v[ok],y[ok]),mae=np.mean(abs(y[ok]-v[ok]))))
  d=pd.DataFrame(dict(year=year,ticker=g.ticker,actual=y,eligible=ok,**preds));detail.append(d)
 p=pd.DataFrame(rows);p.to_csv(O/'annual_forecasts.csv',index=False);pd.concat(detail).to_parquet(O/'annual_predictions.parquet',index=False,compression='zstd');p[p.year.between(2011,2025)].groupby('model')[['ic','mae']].mean().to_csv(O/'annual_summary.csv')
if __name__=='__main__':main()

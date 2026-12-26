"""Descriptive decomposition of realized fixed-support, equal-weight risk (complete-case only)."""
from experiment import *
def main():
 assert sha(ROOT/'coord/inputs/sp500_returns.parquet')=='671ec1ea684b170a5ce4f9358b2b27e7b4d59eebb3d0dd8f0b93863925ec2db4'
 h=pd.read_parquet(O/'annual_holdings.parquet');R=pd.read_parquet(ROOT/'coord/inputs/sp500_returns.parquet');out=[]
 for (lb,date,model),g in h.groupby(['lookback','date','model']):
  if date.year>2025:continue
  end=pd.Timestamp(date.year+1,1,1);x=R.loc[(R.index>date)&(R.index<end),g.ticker].to_numpy()
  ok=np.isfinite(x).all(0)&(np.nan_to_num(x).std(0)>1e-7);x=x[:,ok];n=x.shape[1]
  if n<2:continue
  Q=cov(x);C=corr(Q);v=Q.diagonal();portfolio=Q.mean();ind=np.sqrt(v).mean();diag=v.sum()/n**2;off=portfolio-diag
  out.append(dict(lookback=lb,year=date.year,model=model,selected=len(g),observed=n,mean_individual_vol=ind,mean_pairwise_corr=(C.sum()-n)/(n*(n-1)),diversification_ratio=ind/np.sqrt(portfolio),static_portfolio_vol=np.sqrt(portfolio),diagonal_variance=diag,offdiagonal_variance=off))
 d=pd.DataFrame(out);d.to_csv(O/'diversification_annual.csv',index=False)
 d.groupby(['lookback','model']).mean(numeric_only=True).drop(columns='year').to_csv(O/'diversification_summary.csv')
 print(d.groupby(['lookback','model'])[['observed','mean_individual_vol','mean_pairwise_corr','diversification_ratio','static_portfolio_vol']].mean().loc[2].round(4).to_string())
if __name__=='__main__':main()

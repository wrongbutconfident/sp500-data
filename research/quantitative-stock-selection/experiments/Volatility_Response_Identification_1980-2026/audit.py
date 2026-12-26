from experiment import *
def main():
 F=pd.read_parquet(O/'monthly_fingerprints.parquet');M=pd.read_parquet(ROOT/'coord/inputs/membership.parquet')
 assert not F.duplicated(['origin','ticker']).any()
 assert (F.origin<F.target).all() and (F.target.dt.to_period('M')==F.origin.dt.to_period('M')+1).all()
 known=F[['ticker','origin']].merge(M,on='ticker');active=known[(known.start<=known.origin)&(known.end.isna()|(known.end>known.origin))][['ticker','origin']].drop_duplicates()
 assert len(active)==len(F)
 assert F.target.max()==pd.Timestamp('2026-11-30');assert (F.loc[F.future_end.notna(),'future_end']>F.loc[F.future_end.notna(),'target']).all()
 np.testing.assert_allclose(F.elastic,F.intercept+F.elasticity*log(F.lag_market_vol),equal_nan=True)
 np.testing.assert_allclose(F.elastic_oracle,F.intercept+F.elasticity*log(F.market_vol),equal_nan=True)
 np.testing.assert_allclose(F.joint,(F.elastic+F.event_beta_model)/2,equal_nan=True)
 p=pd.read_csv(O/'primary.csv');assert len(p)==8 and (p.months==180).all()
 c=pd.read_csv(O/'coverage.csv');assert (c.common_observed<=c.common_scored).all()
 R=pd.read_parquet(ROOT/'coord/inputs/sp500_returns.parquet');B=pd.read_parquet(ROOT/'coord/inputs/benchmark_returns.parquet').equal
 L=pd.read_parquet(ROOT/'mdri/results/fingerprints.parquet',columns=['scope','member_at_start','ticker','direction','end','beta']);L=L[(L.scope=='market')&L.member_at_start&L.beta.notna()]
 for r in F.sample(100,random_state=731).itertuples():
  x=log(1+R.loc[:r.origin,r.ticker].iloc[-252:].to_numpy())[:,None];y=log(1+B.loc[:r.origin].iloc[-252:].to_numpy())[:,None]
  v=moments(x,y,227)[0][0];assert np.isclose(log(v),r.baseline252,equal_nan=True)
  for sign,k in [(-1,'event_down_beta'),(1,'event_up_beta')]:
   z=L[(L.ticker==r.ticker)&(L.direction==sign)&(L.end<=r.origin)&(L.end>r.origin-pd.DateOffset(years=5))].beta
   assert np.isclose(z.mean() if len(z)>=2 else np.nan,getattr(r,k),equal_nan=True)
 a=dict(rows=len(F),origins=int(F.origin.nunique()),observed=int(F.actual.notna().sum()),missing=int(F.actual.isna().sum()),unique_and_membership=True,calendar_discipline=True,independent_checks=100,primary_comparisons=len(p),all_180_months=True,no_positive_holm_below_005=bool((p.holm_p>=.05).all()),portfolio_run=False)
 (O/'integrity.json').write_text(json.dumps(a,indent=2)+'\n');print(a)
if __name__=='__main__':main()

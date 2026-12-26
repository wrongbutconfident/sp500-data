from experiment import *
def main():
 f=pd.read_parquet(O/'fingerprints.parquet');g=f[f.member_at_start&(f.year<=2025)].copy()
 rows=[]
 for (scope,d),z in g.groupby(['scope','direction']):
  for k in ['beta','corr','cov','vol','peer_vol']:
   a=z[[k,'base252_'+k]].dropna()
   rows.append(dict(scope=scope,direction=d,metric=k,n=len(a),event_median=a[k].median(),prior_median=a['base252_'+k].median(),paired_median_difference=(a[k]-a['base252_'+k]).median(),fraction_increased=(a[k]>a['base252_'+k]).mean()))
 pd.DataFrame(rows).to_csv(O/'descriptive_shifts.csv',index=False)
 # Prior event ledger at alternate scales; descriptive only, not additional tuned predictions.
 E=pd.read_csv(ROOT/'coord/results/events.csv');L=pd.read_parquet(ROOT/'coord/results/event_ledger.parquet',columns=['event_id','event_correlation','correlation'])
 z=L.merge(E[['event_id','scope','direction','window','year']],on='event_id');z=z[z.year<=2025]
 z['prior_correlation']=-z.correlation
 z.groupby(['scope','direction','window']).agg(rows=('event_id','size'),events=('event_id','nunique'),median_event_corr=('event_correlation','median'),median_formation_corr=('prior_correlation','median')).to_csv(O/'alternate_scale_descriptive.csv')
 # Separate descriptive eras for MSFT; these are user-proposed cuts, not inferred breakpoints.
 p=pd.read_csv(O/'candidate_month_end_profiles.csv',parse_dates=['date'])
 z=p[(p.ticker=='MSFT')&(p.lookback==252)].copy();z['era']=pd.cut(z.date.dt.year,[1980,1999,2008,2020,2026],labels=['pre-2000','2000-08','2009-20','2021-26'])
 z.groupby('era',observed=True)[['beta','corr','cov']].agg(['median','min','max']).to_csv(O/'msft_descriptive_eras.csv')
if __name__=='__main__':main()

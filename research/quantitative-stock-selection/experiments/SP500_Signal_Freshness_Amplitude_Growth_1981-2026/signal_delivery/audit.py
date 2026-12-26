import pathlib,sys,json
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results');s=pd.read_csv(p/'summary.csv');a=pd.read_csv(p/'annual.csv');x=pd.read_csv(p/'selection.csv',parse_dates=['date','latest_signal_date']);h=pd.read_csv(p/'holdings.csv.gz');f=pd.read_csv(p/'freshness_forecasts.csv')
assert len(s)==350*4*11 and len(a)==350*4*46 and len(x)==552*70 and len(h)==len(x)*50
assert (x.latest_signal_date<x.date).all() and (x.latest_growth_year<x.date.dt.year).all()
assert (x.max_weight<=.05+1e-10).all() and (x.min_weight>=.001-1e-10).all()
g=h.groupby(['date','kernel','method']).agg(n=('ticker','nunique'),w=('weight','sum'));assert (g.n==50).all() and np.allclose(g.w,1)
gf=h[h.method.str.startswith('growth')];assert (gf.prior_n_years>=5).all()
# Same names for pure amplitude ablation, plus objective improvement under max-div.
for prefix in ['', 'growth_']:
 eq=h[h.method==prefix+'corr_eq'].sort_values(['date','kernel','ticker']);iv=h[h.method==prefix+'corr_iv'].sort_values(['date','kernel','ticker']);assert np.array_equal(eq[['date','kernel','ticker']].values,iv[['date','kernel','ticker']].values)
 q=x[x.method.isin([prefix+'corr_iv',prefix+'maxdiv'])].pivot(index=['date','kernel'],columns='method',values='diversification_ratio')
 assert (q[prefix+'maxdiv']+1e-9>=q[prefix+'corr_iv']).all()
fd=pd.read_csv(p/'forward_diagnostics.csv.gz');assert np.isfinite(fd.jensen_gap_annualized).all() and (fd.jensen_gap_annualized>=-1e-10).all()
# Forecast same sample sizes for all kernels at each origin & horizon.
assert (f.groupby(['date','horizon_months']).n_complete.nunique()==1).all()
assert (f.groupby(['date','horizon_months']).kernel.nunique()==10).all()
z=np.load(p/'daily_paths.npz');paths=z['paths'];dates=pd.DatetimeIndex(z['dates']);labels=z['strategies'];assert paths.shape==(350,11586,3)
yy=dates.year.to_numpy();err=0
for bps in [0,10,25,50]:
 d=paths[:,:,0]*(1-bps/10000*paths[:,:,1])*(1-bps/10000*paths[:,:,2])-1
 compare=a[a.cost_bps==bps].pivot(index='strategy',columns='year',values='return').reindex(labels)
 actual=np.column_stack([np.prod(1+d[:,yy==y],axis=1)-1 for y in range(1981,2027)])
 err=max(err,float(np.max(abs(compare.values-actual))))
assert err<1e-9
cost=s.query("period=='1981-2025'").pivot(index='strategy',columns='cost_bps',values='cagr');assert (np.diff(cost.values,axis=1)<=1e-12).all()
report=dict(jensen_nonnegative=True,configurations=350,cost_paths=1400,selection_events=len(x),all_50_unique=True,all_target_caps_met=True,same_names_amplitude_ablation=True,maxdiv_improves_inverse_vol=True,prior_growth_min_five=True,normalized_weights=True,lookahead_cutoff_passed=True,forecast_same_samples=True,annual_rosters_exact=len(pd.read_csv(p/'annual_membership_audit.csv')),annual_max_error=err,cost_monotonic=True,maxdiv_iteration_limit=int((x.max_iter>=400).sum()),maxdiv_swap_limit=int((x.method.str.contains('maxdiv')&(x.swaps>=8)).sum()),equal_support_swap_limit=int((x.method.str.contains('corr_')&(x.swaps>=20)).sum()),missing_execution_events=int((x.missing_execution>0).sum()),min_holdings=int(s.min_holdings.min()),max_holdings=int(s.max_holdings.max()),max_stale_weight=float(s.max_stale_weight.max()))
(p/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

import pathlib,sys,json
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results');s=pd.read_csv(p/'summary.csv');a=pd.read_csv(p/'annual.csv');x=pd.read_csv(p/'selection.csv',parse_dates=['date','latest_signal_date']);h=pd.read_csv(p/'holdings.csv.gz');f=pd.read_csv(p/'forward_diagnostics.csv.gz')
assert len(s)==896*4*11 and len(a)==896*4*46 and len(x)==552*56 and len(h)==len(x)*50
assert (x.latest_signal_date<x.date).all()
assert (x.max_weight<=x.cap_pct/100+1e-10).all() and (x.min_weight>=.001-1e-10).all()
g=h.groupby(['date','lookback_months','objective','cap_pct']).agg(n=('ticker','nunique'),w=('target_weight','sum'))
assert (g.n==50).all() and np.allclose(g.w,1)
assert (np.diff(x.pivot(index=['date','lookback_months','objective'],columns='cap_pct',values='objective_scaled').values,axis=1)<=1e-8).all()
z=np.load(p/'daily_paths.npz');paths=z['paths'];dates=pd.DatetimeIndex(z['dates']);labels=z['strategies'];assert paths.shape==(896,11586,3)
yy=dates.year.to_numpy();err=0.
for k,bps in enumerate([0,10,25,50]):
 d=paths[:,:,0]*(1-bps/10000*paths[:,:,1])*(1-bps/10000*paths[:,:,2])-1
 compare=a[a.cost_bps==bps].pivot(index='strategy',columns='year',values='return').reindex(labels)
 actual=np.column_stack([np.prod(1+d[:,yy==year],axis=1)-1 for year in range(1981,2027)])
 err=max(err,float(np.max(abs(compare.values-actual))))
assert err<1e-9
cost=s.query("period=='1981-2025'").pivot(index='strategy',columns='cost_bps',values='cagr');assert (np.diff(cost.values,axis=1)<=1e-12).all()
report={'annual_max_abs_error':err,'configuration_count':896,'cost_paths':3584,'selection_count':len(x),'all_50_unique':True,'all_target_weights_sum_1':True,'all_target_caps_met':True,'nested_cap_objective_monotonic':True,'signal_cutoff_passed':True,'annual_rosters_exact':len(pd.read_csv(p/'annual_membership_audit.csv')),'all_costs_monotonic':True,'max_weight_solver_iter_limit_events':int((x.max_weight_iterations>=1500).sum()),'equal_swap_limit_events':int(((x.cap_pct==2)&(x.swaps>=40)).sum()),'optimized_swap_limit_events':int(((x.cap_pct>2)&(x.swaps>=15)).sum()),'selection_untradeable_events':int((x.execution_missing>0).sum()),'max_stale_weight':float(s.max_stale_weight.max()),'min_held':int(s.min_holdings.min()),'max_held':int(s.max_holdings.max()),'forward_diagnostics_rows':len(f)}
(p/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

"""Independent output reconciliation and risk/turnover checks."""
import pathlib,sys,json
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results')
prior=pathlib.Path(sys.argv[2] if len(sys.argv)>2 else 'prior')
s=pd.read_csv(p/'summary.csv');a=pd.read_csv(p/'annual.csv');d=pd.read_csv(p/'daily_returns.csv.gz',index_col=0,parse_dates=True);t=pd.read_csv(p/'daily_gross_turnover.csv.gz',index_col=0,parse_dates=True);sel=pd.read_csv(p/'selection.csv',parse_dates=['date','latest_signal_date']);events=pd.read_csv(p/'trade_events.csv.gz',parse_dates=['date']);exits=pd.read_csv(p/'forced_exit_audit.csv')
assert len(s)==112*4*11 and len(a)==112*4*46 and d.shape[1]==448
assert (sel.latest_signal_date<sel.date).all()
assert (sel.loc[sel.corr_years>0,'max_pair_corr'].dropna()<=.5+1e-12).all()
assert (sel.selected<=50).all()
assert (events.cash_weight>=0).all()
assert (events.held>=0).all()
assert ((events.date.dt.month-1)%events.strategy.str.split('|',regex=False).str[1].map({'M':1,'Q':3,'S':6,'A':12})==0).equals(events.reselect)
assert ((events.date.dt.month-1)%events.strategy.str.split('|',regex=False).str[2].map({'M':1,'Q':3,'S':6,'A':12})==0).equals(events.rebalance)
annual_error=0
for row in a.itertuples():
 x=d[f'{row.strategy}|{row.cost_bps}bps'];x=x[x.index.year==row.year];annual_error=max(annual_error,abs(np.prod(1+x)-1-row[4]))
assert annual_error<1e-7
full=s[s.period=='1981-2025'];cost=full.pivot(index='strategy',columns='cost_bps',values='cagr')
assert (np.diff(cost.values,axis=1)<=1e-12).all()
recon=pd.read_csv(p/'annual_selection_reconciliation.csv');mem=pd.read_csv(p/'annual_membership_reconciliation.csv')
old=pd.read_csv(prior/'summary.csv').query("universe=='unrestricted' and period=='1981-2025'")
new=full.query("reselect=='A' and rebalance=='A' and cost_bps==10").copy()
new['old_strategy']='unrestricted|'+new.vol_years.astype(str)+'y|'+new.corr_years.map(lambda x:f'{x}y' if x else 'none')
merged=new.merge(old[['strategy','cagr','daily_vol','daily_mark_max_drawdown','mean_turnover']],left_on='old_strategy',right_on='strategy',suffixes=('_new','_old'))
merged['cagr_difference']=merged.cagr_new-merged.cagr_old
merged.to_csv(p/'annual_baseline_comparison.csv',index=False)
report={'daily_rows':len(d),'daily_columns':len(d.columns),'annual_max_reconciliation_error':annual_error,'signals_before_execution':True,'all_correlation_caps_satisfied':True,'cost_monotonic':True,'annual_rosters_exact':int((mem.prior_only.isna()&mem.interval_only.isna()).sum()),'annual_rosters_total':len(mem),'annual_selections_exact':int(((recon.prior_n==recon.overlap)&(recon.now_n==recon.overlap)).sum()),'annual_selections_total':len(recon),'forced_exit_ticker_dates':len(exits),'forced_exit_stale_over_1_session':int((exits.staleness_sessions>1).sum()),'forced_exit_removal_day_quote_exists':int(exits.removal_day_quote_exists.sum()),'over_50_held_events':int((events.held>50).sum()),'selected_untradeable_events':int((events.selected_untradeable>0).sum()),'frozen_held_events':int((events.frozen_held>0).sum()),'selection_untradeable_events':int((sel.untradeable_at_execution>0).sum()),'max_stale_weight_all':float(s.max_stale_weight.max())}
(p/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
P=Path(__file__).resolve().parent;R=P/'results'
s=pd.read_csv(R/'summary.csv');old=pd.read_csv(P/'inputs/original_control.csv');h=pd.read_csv(R/'annual_holdings.csv');e=pd.read_csv(R/'eligibility.csv');a=pd.read_csv(R/'annual.csv');d=pd.read_csv(R/'daily_returns.csv.gz',index_col=0,parse_dates=True)
p=s[(s.model=='SP500')&(s.period=='full')].merge(old[old.period=='1981-2025'],on='cost_bps',suffixes=('_new','_old'))
m={k:float((p[a]-p[b]).abs().max()) for k,a,b in [('CAGR','cagr_new','cagr_old'),('vol','vol','daily_vol'),('Sharpe','sharpe','daily_excess_sharpe'),('DD','drawdown','daily_max_drawdown')]}
assert max(m.values())<1e-10
assert h.groupby(['model','date']).ticker.nunique().eq(50).all()
assert h.groupby(['model','date']).variance_share.sum().sub(1).abs().max()<1e-12
assert h.loc[h.model.isin(['SP500','SP500_matched']),'sp_member'].all()
assert h.loc[h.model.eq('World89'),'world89'].all()
assert (h.loc[h.model.eq('Union'),'world89']|h.loc[h.model.eq('Union'),'sp_member']).all()
ret=a[(a.cost_bps==10)&(a.year<2026)].pivot(index='year',columns='model',values='return')
vol=d.groupby(d.index.year).std()*np.sqrt(252);vol=vol.loc[:2025]
paired=pd.DataFrame({'union_return':ret.Union,'sp_return':ret.SP500,'matched_return':ret.SP500_matched,'union_vol':vol.Union_10,'sp_vol':vol.SP500_10,'matched_vol':vol.SP500_matched_10});paired.to_csv(R/'paired_years.csv')
audit={'max_abs_baseline_difference':m,'annual_target_signals':h.groupby('model').date.nunique().to_dict(),'all_targets_unique_50':True,'all_target_variance_shares_sum_to_one':True,'membership_audit_pass':True,'union_higher_return_years':int((ret.Union>ret.SP500).sum()),'union_lower_vol_years':int((vol.Union_10<vol.SP500_10).sum()),'union_higher_return_years_matched':int((ret.Union>ret.SP500_matched).sum()),'union_lower_vol_years_matched':int((vol.Union_10<vol.SP500_matched_10).sum())}
(R/'audit.json').write_text(json.dumps(audit,indent=2));print(audit)

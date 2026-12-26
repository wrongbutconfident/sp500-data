import pathlib,sys
import pandas as pd,numpy as np
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results');s=pd.read_csv(p/'summary.csv');x=pd.read_csv(p/'selection.csv');f=pd.read_csv(p/'forward_diagnostics.csv.gz')
full=s.query("period=='1981-2025'").copy()
for metric in ['cagr','daily_excess_sharpe']:
 full[metric+'_rank']=full.groupby('cost_bps')[metric].rank(ascending=False,method='min')
full.to_csv(p/'full_rankings.csv',index=False)
q=full.query('cost_bps==10');print('Top 12 CAGR:');print(q.nlargest(12,'cagr')[['strategy','cagr','daily_vol','daily_excess_sharpe','daily_max_drawdown','mean_annual_oneway_turnover']].to_string(index=False))
print('Top 12 Sharpe:');print(q.nlargest(12,'daily_excess_sharpe')[['strategy','cagr','daily_vol','daily_excess_sharpe','daily_max_drawdown','mean_annual_oneway_turnover']].to_string(index=False))
m=q.groupby(['objective','cap_pct']).agg(cagr=('cagr','mean'),sharpe=('daily_excess_sharpe','mean'),vol=('daily_vol','mean'),drawdown=('daily_max_drawdown','mean'),turnover=('mean_annual_oneway_turnover','mean')).reset_index();m.to_csv(p/'objective_cap_means.csv',index=False)
print('Mean by cap:');print(m.to_string(index=False))
print('Best per family:');print(q.sort_values('cagr',ascending=False).groupby(['objective','cap_pct']).head(1)[['strategy','cagr','daily_vol','daily_excess_sharpe','daily_max_drawdown','mean_annual_oneway_turnover']].to_string(index=False))
print('Best Sharpe per family:');print(q.sort_values('daily_excess_sharpe',ascending=False).groupby(['objective','cap_pct']).head(1)[['strategy','cagr','daily_vol','daily_excess_sharpe','daily_max_drawdown','mean_annual_oneway_turnover']].to_string(index=False))
print('Selection summaries:');z=x.groupby(['objective','cap_pct']).agg(past_rho=('weighted_pair_corr','mean'),estimated_vol=('estimated_portfolio_vol','mean'),individual_vol=('mean_stock_vol','mean'),effective_holdings=('effective_holdings','mean'));z.to_csv(p/'selection_means.csv');print(z)
f['delta']=f.forward_corr-f.past_corr_same_subset
d=f.groupby(['objective','cap_pct','lookback_months','horizon_months']).agg(n=('forward_corr','count'),past=('past_corr_same_subset','mean'),future=('forward_corr','mean'),delta=('delta','mean'),future_vol=('forward_vol','mean'),coverage=('original_weight_covered','mean')).reset_index();d.to_csv(p/'forecast_summary.csv',index=False)
print('Forward 12m average:');print(d.query('horizon_months==12').groupby(['objective','cap_pct'])[['past','future','delta','future_vol','coverage']].mean().to_string())
for obj in ['corr','var']:
 print('best by cost',obj);print(full.query('objective==@obj').sort_values('cagr',ascending=False).groupby('cost_bps').head(1)[['cost_bps','strategy','cagr','daily_excess_sharpe']].to_string(index=False))
print('best by subperiod:');print(s.query("cost_bps==10 and period in ['1981-1994','1995-2009','2010-2025']").sort_values('cagr',ascending=False).groupby(['period','objective']).head(1)[['period','strategy','cagr','daily_excess_sharpe']].to_string(index=False))

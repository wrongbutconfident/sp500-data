"""Compare common full-period, subperiod, cost and provisional performance."""
import pathlib,sys
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results');s=pd.read_csv(p/'summary.csv')
f=s.query("period=='1981-2025' and corr_years>0").copy()
f['pair']=f.vol_years.astype(str)+'y/'+f.corr_years.astype(str)+'y'
f['cagr_rank']=f.groupby('cost_bps').cagr.rank(ascending=False,method='min')
f['sharpe_rank']=f.groupby('cost_bps').daily_excess_sharpe.rank(ascending=False,method='min')
f.sort_values(['cost_bps','cagr_rank']).to_csv(p/'constrained_rankings.csv',index=False)
m=f.groupby(['cost_bps','reselect','rebalance']).agg(mean_cagr=('cagr','mean'),median_cagr=('cagr','median'),mean_sharpe=('daily_excess_sharpe','mean'),mean_drawdown=('daily_max_drawdown','mean'),mean_oneway_turnover=('mean_annual_oneway_turnover','mean'),mean_holdings=('mean_holdings','mean')).reset_index()
m.to_csv(p/'frequency_pair_average.csv',index=False)
q=s.query("cost_bps==10 and corr_years>0").copy();q=q[q.period.isin(['1981-1994','1995-2009','2010-2025'])];q['cagr_rank']=q.groupby('period').cagr.rank(ascending=False,method='min');q['sharpe_rank']=q.groupby('period').daily_excess_sharpe.rank(ascending=False,method='min');q.sort_values(['period','cagr_rank']).to_csv(p/'subperiod_rankings.csv',index=False)
print('Top full period at every cost:')
print(f.sort_values(['cost_bps','cagr_rank']).groupby('cost_bps').head(5)[['cost_bps','strategy','cagr','daily_vol','daily_excess_sharpe','daily_max_drawdown','mean_annual_oneway_turnover','incomplete_selections']].to_string(index=False))
print('\nMean CAGR at 10 bps:');print(m.query('cost_bps==10').pivot(index='reselect',columns='rebalance',values='mean_cagr').reindex(index=['M','Q','S','A'],columns=['M','Q','S','A']).to_string())
print('\nAnnual baseline 10bps:');print(s.query("period=='1981-2025' and cost_bps==10 and reselect=='A' and rebalance=='A'")[['strategy','cagr','daily_vol','daily_excess_sharpe','daily_max_drawdown','mean_annual_oneway_turnover']].to_string(index=False))
print('\nTop Sharpe at 10bps:');print(f.query('cost_bps==10').nlargest(5,'daily_excess_sharpe')[['strategy','cagr','daily_excess_sharpe','daily_vol','daily_max_drawdown','mean_annual_oneway_turnover']].to_string(index=False))
print('\nBest per subperiod:');print(q.sort_values(['period','cagr_rank']).groupby('period').head(3)[['period','strategy','cagr','daily_excess_sharpe']].to_string(index=False))
print('\nBest unrestricted 10bps:');print(s.query("period=='1981-2025' and cost_bps==10 and corr_years==0").nlargest(5,'cagr')[['strategy','cagr','daily_excess_sharpe','daily_max_drawdown','mean_annual_oneway_turnover']].to_string(index=False))

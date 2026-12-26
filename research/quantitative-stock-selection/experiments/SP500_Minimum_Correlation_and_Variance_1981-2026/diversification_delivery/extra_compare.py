import pathlib,sys
import pandas as pd,numpy as np
p=pathlib.Path(sys.argv[1]);s=pd.read_csv(p/'summary.csv');q=s.query("period=='1981-2025' and cost_bps==10")
print('Equal vs optimized by lookback: mean across 16 frequencies and caps (caps separate)')
print(q.groupby(['objective','lookback_months','cap_pct']).cagr.mean().unstack().to_string())
print('Mean full CAGR for schedules, each objective and cap:');print(q.groupby(['objective','cap_pct','reselect','rebalance']).cagr.mean().groupby(level=[0,1]).nlargest(1).to_string())
print('Best risk metrics:');print(q.sort_values('daily_vol').groupby(['objective','cap_pct']).head(1)[['strategy','cagr','daily_vol','daily_max_drawdown','daily_excess_sharpe']].to_string(index=False))
print('2026 for best CAGR for each family:')
t=q.sort_values('cagr',ascending=False).groupby(['objective','cap_pct']).head(1);u=s.query("period=='2026-2026' and cost_bps==10");print(t[['strategy','cagr']].merge(u[['strategy','total_return']],on='strategy').to_string(index=False))
print('Best portfolios subperiod CAGRs:')
u=s.query("cost_bps==10 and period in ['1981-1994','1995-2009','2010-2025']");print(u[u.strategy.isin(t.strategy)].pivot(index='strategy',columns='period',values='cagr').to_string())
print('Forward corr lookbacks equal & 5%:')
f=pd.read_csv(p/'forecast_summary.csv');print(f.query("horizon_months==12 and objective=='corr' and cap_pct in [2,5]")[['lookback_months','cap_pct','past','future','future_vol','coverage']].to_string(index=False))

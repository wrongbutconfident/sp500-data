"""Matched comparisons by kernel/schedule/cost and growth screen."""
import pathlib,sys,pandas as pd,numpy as np
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results')
s=pd.read_csv(p/'summary.csv').query("period=='1981-2025'")
pairs=[('corr_eq','corr_iv'),('corr_iv','maxdiv'),('corr_eq','growth_corr_eq'),('corr_iv','growth_corr_iv'),('maxdiv','growth_maxdiv'),('growth_eq','growth_maxdiv'),('growth_corr_eq','growth_corr_iv'),('growth_corr_iv','growth_maxdiv')]
rows=[];details=[]
for src,dst in pairs:
 for cost in [0,10,25,50]:
  a=s.query('cost_bps==@cost and method==@src');b=s.query('cost_bps==@cost and method==@dst');m=a.merge(b,on=['kernel','reselect','rebalance','cost_bps'],suffixes=('_a','_b'));assert len(m)==50
  d=m.cagr_b-m.cagr_a;v=m.daily_vol_b-m.daily_vol_a;sh=m.daily_excess_sharpe_b-m.daily_excess_sharpe_a
  rows.append((src,dst,cost,len(m),d.mean(),(d>0).mean(),v.mean(),sh.mean(),(sh>0).mean()))
  for row in m.itertuples():details.append((src,dst,cost,row.kernel,row.reselect,row.rebalance,row.cagr_b-row.cagr_a,row.daily_vol_b-row.daily_vol_a,row.daily_excess_sharpe_b-row.daily_excess_sharpe_a))
df=pd.DataFrame(rows,columns=['source','target','cost_bps','matched_pairs','mean_cagr_difference','fraction_cagr_improved','mean_vol_difference','mean_sharpe_difference','fraction_sharpe_improved']);df.to_csv(p/'matched_ablation.csv',index=False);pd.DataFrame(details,columns=['source','target','cost_bps','kernel','reselect','rebalance','cagr_difference','vol_difference','sharpe_difference']).to_csv(p/'matched_ablation_details.csv',index=False);print(df.query('cost_bps==10').to_string(index=False))

import pathlib,sys,pandas as pd,numpy as np
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results');f=pd.read_csv(p/'freshness_forecasts.csv',parse_dates=['date']);f['period']=pd.cut(f.date.dt.year,[1980,1994,2009,2025],labels=['1981-1994','1995-2009','2010-2025'])
cols=['rho_rank_ic','rho_rmse','vol_rank_ic','log_vol_rmse']
q=f.groupby(['period','horizon_months','kernel'],observed=True)[cols].mean().reset_index();q.to_csv(p/'freshness_subperiod.csv',index=False)
print('Best correlation rank kernel each horizon & era:');print(q.sort_values('rho_rank_ic',ascending=False).groupby(['period','horizon_months'],observed=True).head(1).to_string(index=False))
rows=[]
for horizon in [1,3,12]:
 for k in ['ew3','ew6','ew12']:
  a=f.query("horizon_months==@horizon and kernel=='36m'").set_index('date');b=f.query('horizon_months==@horizon and kernel==@k').set_index('date');diff=b[cols]-a[cols]
  rows.append((horizon,k,len(diff),diff.rho_rank_ic.mean(),(diff.rho_rank_ic>0).mean(),diff.rho_rmse.mean(),(diff.rho_rmse<0).mean(),diff.vol_rank_ic.mean(),diff.log_vol_rmse.mean()))
z=pd.DataFrame(rows,columns=['horizon_months','ew_kernel','matched_origins','rho_rank_ic_delta','rho_rank_ic_win_fraction','rho_rmse_delta','rho_rmse_win_fraction','vol_rank_ic_delta','log_vol_rmse_delta']);z.to_csv(p/'freshness_ew_matched.csv',index=False);print(z.to_string(index=False))

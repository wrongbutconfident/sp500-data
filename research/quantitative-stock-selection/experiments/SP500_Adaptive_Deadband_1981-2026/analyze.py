import argparse,pathlib,json
import numpy as np,pandas as pd
P=pathlib.Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--frequency',required=True);p.add_argument('--diversification',required=True);p.add_argument('--signal',required=True);a=p.parse_args();o=P(a.out)
 s=pd.read_csv(o/'summary.csv');q=s[s.period=='1981-2025'].copy()
 metrics=['cagr','daily_excess_sharpe','daily_vol','daily_max_drawdown','mean_annual_oneway_turnover','reset_events']
 keys=['model','reselect','cost_bps','period'];base=s[s.rule=='calendar_M'][keys+metrics].rename(columns={m:m+'_monthly' for m in metrics})
 comp=s.merge(base,on=keys,validate='many_to_one')
 for m in metrics:comp['delta_'+m]=comp[m]-comp[m+'_monthly']
 comp.to_csv(o/'paired_comparison.csv',index=False)
 cols=['delta_'+m for m in metrics];z=comp[~comp.rule.str.startswith('calendar')]
 agg=z.groupby(['rule','cost_bps','period']).agg(**{f'mean_{c}':(c,'mean') for c in cols},**{f'median_{c}':(c,'median') for c in cols},groups=('strategy','size'),share_higher_sharpe=('delta_daily_excess_sharpe',lambda x:(x>1e-9).mean()),share_higher_cagr=('delta_cagr',lambda x:(x>1e-9).mean()),share_lower_turnover=('delta_mean_annual_oneway_turnover',lambda x:(x<-1e-9).mean())).reset_index()
 agg.to_csv(o/'rule_robustness.csv',index=False)
 audit=[]
 for source in ['frequency','diversification','signal']:
  old=pd.read_csv(P(getattr(a,source))/'summary.csv')
  for model in s.model.unique():
   if source=='frequency' and model.startswith('LV'):
    v,c=map(int,model[2:].split('/'));z=old[(old.vol_years==v)&(old.corr_years==c)]
   elif source=='diversification' and model=='MinVar24m':z=old[(old.lookback_months==24)&(old.objective=='var')&(old.cap_pct==2)]
   elif source=='signal' and model in ['GrowthCorr120m','GrowthCorrIV60m']:
    k,m={'GrowthCorr120m':('120m','growth_corr_eq'),'GrowthCorrIV60m':('60m','growth_corr_iv')}[model];z=old[(old.kernel==k)&(old.method==m)]
   else:continue
   for m in ['M','A']:
    x=z[z.rebalance==m]
    if m=='A':x=x[x.reselect=='A']
    j=s[(s.model==model)&(s.rule=='calendar_'+m)].merge(x,on=['reselect','cost_bps','period'],suffixes=('','_prior'))
    for metric in metrics[:5]:
     err=np.max(abs(j[metric]-j[metric+'_prior'])) if len(j) else np.nan
     audit.append(dict(model=model,control=m,metric=metric,rows=len(j),max_absolute_error=err))
 pd.DataFrame(audit).to_csv(o/'calendar_reconciliation.csv',index=False)
 # Calendar resets with equal or shorter period than reselection replicate the original policies.
 v=pd.DataFrame(audit);assert v.max_absolute_error.dropna().max()<1e-8,v
 print('calendar audit maximum error',v.max_absolute_error.max())
 print(agg[(agg.cost_bps==10)&(agg.period=='1981-2025')].sort_values('mean_delta_daily_excess_sharpe',ascending=False)[['rule','mean_delta_cagr','mean_delta_daily_excess_sharpe','mean_delta_mean_annual_oneway_turnover','share_higher_sharpe','share_higher_cagr']].to_string(index=False))
if __name__=='__main__':main()

import argparse,pathlib,json
import numpy as np,pandas as pd
P=pathlib.Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--cache',required=True);p.add_argument('--prior',required=True);a=p.parse_args();o=P(a.out);c=P(a.cache)
 s=pd.concat([pd.read_csv(f) for f in sorted(o.glob('*_summary.csv'))],ignore_index=True);ann=pd.concat([pd.read_csv(f) for f in sorted(o.glob('*_annual.csv'))],ignore_index=True)
 assert len(s.strategy.unique())==260 and len(s)==260*6*10
 s.to_csv(o/'summary.csv',index=False);ann.to_csv(o/'annual.csv',index=False)
 cols=['cagr','daily_excess_sharpe','daily_vol','daily_max_drawdown','mean_annual_oneway_turnover','reset_events','discretionary_swaps','mandatory_fills']
 keys=['model','cost_bps','period'];b=s[s.rule=='calendar_M'][keys+cols].rename(columns={x:x+'_monthly' for x in cols});j=s.merge(b,on=keys,validate='many_to_one')
 for x in cols:j['delta_'+x]=j[x]-j[x+'_monthly']
 j.to_csv(o/'paired_comparison.csv',index=False)
 agg=j.groupby(['rule','cost_bps','period']).agg(**{f'mean_{m}':(m,'mean') for m in cols},**{f'mean_delta_{m}':('delta_'+m,'mean') for m in cols},groups=('model','size'),higher_sharpe=('delta_daily_excess_sharpe',lambda x:(x>1e-10).sum()),higher_cagr=('delta_cagr',lambda x:(x>1e-10).sum())).reset_index();agg.to_csv(o/'rule_robustness.csv',index=False)
 # Compare 2/2 monthly etc with frozen prior equal-weight optimizer and fixed weight deadband.
 prior=pd.read_csv(a.prior);prior=prior[(prior.model=='MinVar24m')&(prior.rule=='aggregate_0.025_full')]
 ss=s[(s.model=='2y/2y')&s.control].copy();ss['reselect']=ss.assessment
 check=ss.merge(prior,on=['reselect','cost_bps','period'],suffixes=('','_prior'));audit=[]
 for m in ['cagr','daily_excess_sharpe','daily_vol','daily_max_drawdown','mean_annual_oneway_turnover']:
  audit.append(dict(metric=m,rows=len(check),max_abs_error=float(abs(check[m]-check[m+'_prior']).max())))
 pd.DataFrame(audit).to_csv(o/'prior_calendar_reconciliation.csv',index=False)
 # Direct audit of all support transitions and stored monthly target snapshots.
 dates=pd.DatetimeIndex(np.load(c/'dates.npy'));active=np.load(c/'active.npy',mmap_mode='r');r=np.load(c/'returns.npy',mmap_mode='r');first=dates.searchsorted('1981-01-01');audit=[]
 for f in sorted(o.glob('*_support.npz')):
  z=np.load(f);event=z['event_day'];ids=z['target_ids'];strategies=z['event_strategy'];bad=dups=0
  for d,row in zip(event,ids):
   k=row[row>=0];bad+=int((active[first+d,k]==0).sum());dups+=len(k)-len(set(k))
  # New additions must be complete across BOTH windows through prior close; monthly-first cutoff matches code.
  # Check every added name using per-name missing-count prefix arrays.
  n1,n2=map(lambda t:int(t.rstrip('y')),f.stem.split('_')[:2]);base=pd.DatetimeIndex(np.where(np.r_[True,dates.to_period('M')[1:]!=dates.to_period('M')[:-1]],dates.to_period('M').start_time.to_numpy(),dates.to_numpy()));lo=dates.searchsorted(base-pd.DateOffset(years=max(n1,n2)))
  missing=np.vstack([np.zeros((1,r.shape[1]),np.int32),np.cumsum(~np.isfinite(r),axis=0,dtype=np.int32)])
  prev=[set() for _ in z['strategies']];ineligible=0;adds=0
  for d,k,row in zip(event,strategies,ids):
   st=set(row[row>=0]);new=list(st-prev[k]);adds+=len(new)
   if new:ineligible+=int((missing[first+d,new]-missing[lo[first+d],new]>0).sum())
   prev[k]=st
  assert bad==dups==ineligible==0,(f,bad,dups,ineligible)
  audit.append(dict(model=f.stem.replace('_support',''),transitions=len(event),new_additions=adds,nonmember_targets=bad,duplicate_targets=dups,incomplete_history_additions=ineligible))
 pd.DataFrame(audit).to_csv(o/'support_audit.csv',index=False)
 print('support audit',audit)
 print('reconciliation',pd.read_csv(o/'prior_calendar_reconciliation.csv').to_string(index=False))
 print('best 10 bps',s[(s.period=='1981-2025')&(s.cost_bps==10)].sort_values('daily_excess_sharpe',ascending=False)[['strategy','cagr','daily_excess_sharpe','daily_vol','mean_annual_oneway_turnover','discretionary_swaps','reset_events']].head(10).to_string(index=False))
 print('average rules 0 bps',agg[(agg.cost_bps==0)&(agg.period=='1981-2025')].sort_values('mean_daily_excess_sharpe',ascending=False)[['rule','mean_cagr','mean_daily_excess_sharpe','mean_mean_annual_oneway_turnover','mean_discretionary_swaps','mean_reset_events']].head(15).to_string(index=False))
if __name__=='__main__':main()

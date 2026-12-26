from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def summarize():
 a=pd.read_parquet(O/'response_origin.parquet');p=O/'prior_control_origin.csv'
 if p.exists():a=pd.concat([a,pd.read_csv(p)],ignore_index=True)
 q=O/'response_endpoint_sensitivity.csv'
 if q.exists():
  g=pd.read_csv(q);a=pd.concat([a,g[(g.sensitivity=='available')&g.method.str.startswith('raw_return_sync')].drop(columns='sensitivity')],ignore_index=True)
 a['delta']=a.ic-a.matched_beta_ic
 rows=[]
 for split in ['dev','val']:
  x=a[a.origin+a.horizon-1<=2005] if split=='dev' else a[a.origin>=2006]
  for k,g in x.groupby(['universe','lookback','horizon','method','target']):
   g=g.sort_values('origin');m,lo,hi,p=block_stats(g.ic,max(3,k[2]));d,dl,dh,dp=block_stats(g.delta,max(3,k[2]));rows.append((split,*k,g.ic.notna().sum(),g.n.mean(),m,lo,hi,p,d,dl,dh,dp))
 s=pd.DataFrame(rows,columns=['split','universe','lookback','horizon','method','target','years','mean_n','IC','lo','hi','p','delta','delta_lo','delta_hi','delta_p']);s['BY_delta']=np.nan;s['BY_ic']=np.nan
 for k,g in s.groupby(['split','universe']):s.loc[g.index,'BY_delta']=by(g.delta_p);s.loc[g.index,'BY_ic']=by(g.p)
 s.to_csv(O/'response_summary.csv',index=False)
 s['family']=np.where(s.method.str.contains(r'\|'),'departure',np.where(s.method.str.startswith('prior'),'prior','control'))
 d=s[(s.split=='dev')&(s.universe=='SP')&(s.years>=8)&(s.mean_n>=30)]
 k=['target','horizon','family'];best=d.sort_values('IC',ascending=False).drop_duplicates(k);keys=['universe','lookback','horizon','method','target'];v=s[s.split=='val'];locked=best.merge(v,on=keys,suffixes=('_dev','_val'));locked.to_csv(O/'development_locked_response.csv',index=False)
 print(locked[locked.horizon==3][['target','family_dev','lookback','method','years_val','IC_dev','IC_val','delta_val','delta_lo_val','delta_hi_val','BY_delta_val']].to_string(index=False))
 # visuals
 w=pd.read_csv(O/'SP_growth_workload.csv');w=w[w.common].groupby('rule')[['eligible','passed']].sum();s1=pd.read_csv(O/'SP_growth_summary.csv');s1=s1[(s1.split=='val')&s1.common&(s1.horizon==5)&(s1['mode']=='proxy')].set_index('rule')
 rules=['3y_0','5y_0','7y_0','10y_0','5y_0.05','5y_0.1','all_0','either3_10_0'];q=s1.loc[rules];fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(rules));ax.bar(x-.18,q.n_rej/(q.n_pass+q.n_rej),.36,label='Validation rejection');ax.bar(x+.18,q.fnr,.36,label='Future top-quintile rejected');ax.set_xticks(x,rules,rotation=35,ha='right');ax.set_ylabel('Fraction');ax.legend();fig.tight_layout();fig.savefig(O/'growth_validation.png',dpi=160);plt.close(fig)
 m=pd.read_csv(O/'market_states.csv');m.date=pd.to_datetime(m.date);fig,ax=plt.subplots(figsize=(13,5)); 
 for name,g in m.groupby('model'):ax.plot(g.date,g.median_residual,label=name,lw=1)
 ax.axhline(-.1,c='k',ls='--');ax.set_ylabel('Median log departure from company trend');ax.legend(ncol=4);fig.tight_layout();fig.savefig(O/'market_trend_departures.png',dpi=160);plt.close(fig)
 g=locked[(locked.horizon==3)&(locked.target.isin(['abs','innovation','level','neg_cov']))];fig,ax=plt.subplots(figsize=(10,5));g.pivot(index='target',columns='family_dev',values='IC_val').plot.bar(ax=ax);ax.set_ylabel('Validation mean rank IC');ax.axhline(0,c='k',lw=.8);fig.tight_layout();fig.savefig(O/'locked_prediction.png',dpi=160);plt.close(fig)
if __name__=='__main__':summarize()

import pandas as pd,numpy as np
from scipy.stats import t
R=pd.read_parquet('origin_results.parquet')
key=['universe','reference','horizon','lookback','frequency','q','metric']
# Development only outcomes finishing by 2010. Tests 2011+, exclude 2026/provisional.
splits={'development':R[(R.origin>=1999)&(R.origin+R.horizon<=2011)],'test':R[R.origin>=2011],'full_common_origins':R[R.origin>=1999],'full_available':R}
out=[]
for split,a in splits.items():
 for k,g in a.groupby(key):
  good=g.dropna(subset=['ic']);h=k[2]
  if not len(good):continue
  non=good[(good.origin-(2011 if split=='test' else 1999))%h==0].ic
  se=non.std()/np.sqrt(len(non)) if len(non)>1 else np.nan
  crit=t.ppf(.975,len(non)-1) if len(non)>1 else np.nan
  out.append((*k,split,len(good),good.n.mean(),good.train_tail.mean(),good.future_tail_common.mean(),good.ic.mean(),good.ic.median(),good.lift.mean(),good.top_future_mean.mean(),good.positive_hit.mean(),good.top_bottom_spread.mean(),good.persistence.mean(),len(non),non.mean(),se,non.mean()-crit*se,non.mean()+crit*se))
col=key+['split','origins','mean_n','mean_train_tail','mean_future_tail_common','mean_ic','median_ic','mean_lift','mean_top_future','mean_top_hit','mean_spread','mean_persistence','nonoverlap_n','nonoverlap_ic','nonoverlap_se','nonoverlap_lo95','nonoverlap_hi95']
S=pd.DataFrame(out,columns=col);S.to_csv('method_summary.csv',index=False)
# Lock independently for each reference on average 1/3/5y common monthly outcome IC
# on historical S&P only. At least five dev origins at each horizon; avoid duplicate
# excess/abs ranks. Controls are selected separately; World88 never used to tune.
keys=['reference','lookback','frequency','q','metric']
dev=S[(S.universe=='SP500')&(S.split=='development')&(S.origins>=5)&(S.metric!='excess')]
g=dev.groupby(keys).agg(horizons=('horizon','nunique'),dev_ic=('mean_ic','mean')).reset_index()
g=g[g.horizons==3];g['type']=np.where(g.q==1,'control','conditional')
g=g.sort_values('dev_ic',ascending=False)
g.to_csv('development_ranking.csv',index=False)
wins=g.groupby(['reference','type']).head(1);wins.to_csv('locked_methods.csv',index=False)
worst=g.groupby(['reference','type']).tail(1);worst.to_csv('development_weakest.csv',index=False)
keep=pd.concat([wins.assign(rank='best_dev'),worst.assign(rank='worst_dev')])
sel=S.merge(keep,on=keys,how='inner')
sel.to_csv('locked_method_results.csv',index=False)
print('WINNERS\n',wins.to_string(index=False),'\nWORST\n',worst.to_string(index=False))
print(sel[(sel.split=='test')&(sel.horizon==1)][['universe','reference','rank','type','lookback','frequency','q','metric','origins','mean_ic','mean_lift','mean_top_hit','mean_persistence','nonoverlap_lo95','nonoverlap_hi95']].to_string(index=False))
# Rankings at Jan 2026 for the locked conditional signal, including diagnostic participants.
L=pd.read_parquet('latest_signals.parquet')
a=L.merge(wins[wins.type=='conditional'],on=keys)
a['rank']=a.groupby(['universe','reference']).score.rank(ascending=False,method='min')
a.sort_values(['universe','reference','rank']).to_csv('locked_latest_rankings.csv',index=False)
print('TOP 10 JAN 2026\n',a.sort_values('rank').groupby(['universe','reference']).head(10)[['universe','reference','rank','ticker','score','tail_n']].to_string(index=False))
print('HELD OUT JAN 2026\n',a[a.held_out][['reference','ticker','rank','score','tail_n']].to_string(index=False))
d=pd.read_parquet('diagnostic_history.parquet').merge(wins[wins.type=='conditional'],on=keys)
d.to_csv('locked_diagnostic_history.csv',index=False)

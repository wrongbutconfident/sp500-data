import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import t
R=pd.concat([pd.read_parquet(p) for p in sorted(Path('.').glob('*_origins.parquet'))],ignore_index=True)
keys=['universe','reference','horizon','lookback','frequency','q','metric']
fields=['persistence','positive_hit','n_scored','n_future','top_n','train_tail_median']+[c for c in R if c.endswith(('_ic','_top','_all','_top_observed'))]
splits={'development':R[(R.origin>=1999)&(R.origin+R.horizon<=2011)],'reused_test':R[R.origin>=2011],'full_available':R,'common_1999':R[R.origin>=1999]}
all_s=[]
for label,a in splits.items():
 g=a.groupby(keys,sort=False); o=g[fields].mean();o['origins']=g.size()
 for target in ['equal_abs','equal_residual','own_abs','own_residual']:
  o[target+'_origins']=g[target+'_ic'].count()
  anchor=2011 if label=='reused_test' else 1999
  non=a[(a.origin-anchor)%a.horizon==0].groupby(keys,sort=False)[target+'_ic'].agg(['count','mean','std'])
  se=non['std']/np.sqrt(non['count']);crit=t.ppf(.975,non['count']-1)
  o[target+'_nonoverlap_n']=non['count'];o[target+'_lo95']=non['mean']-crit*se;o[target+'_hi95']=non['mean']+crit*se
 o['split']=label;all_s.append(o.reset_index())
S=pd.concat(all_s,ignore_index=True);S.to_csv('method_summary.csv.gz',index=False,compression='gzip')
# Lock independently per reference, family, and target solely on 1999-2010 S&P completed outcomes.
k=['reference','lookback','frequency','q','metric']
D=S[(S.universe=='SP500')&(S.split=='development')].copy()
family={'abs':'previous_raw','neg_beta':'previous_raw','neg_corr':'previous_raw','neg_cov':'previous_raw','ordinary_neg_beta':'ordinary_beta','ordinary_neg_corr':'ordinary_other','ordinary_neg_vol':'ordinary_other','ordinary_mean':'ordinary_other','resid_full':'residual_full','resid_nonadverse':'residual_nonadverse','asym_beta':'asymmetric_beta','piecewise':'piecewise','quadratic':'quadratic','positive_freq':'positive_frequency'}
wins=[]; ranking=[]
for target in ['equal_abs','equal_residual','own_abs','own_residual']:
 a=D[D[target+'_origins']>=5]
 g=a.groupby(k).agg(horizons=('horizon','nunique'),dev_ic=(target+'_ic','mean')).reset_index()
 g=g[g.horizons==3].sort_values('dev_ic',ascending=False)
 g['family']=g.metric.map(family);g['target']=target
 ranking.append(g)
 wins.append(g.groupby(['reference','family']).head(1).assign(lock='family_best'))
 wins.append(g.groupby('reference').head(1).assign(lock='overall_best'))
 wins.append(g.groupby('reference').tail(1).assign(lock='overall_weakest'))
W=pd.concat(wins);W.to_csv('locked_methods.csv',index=False);pd.concat(ranking).to_csv('development_rankings.csv',index=False)
old=pd.read_csv('inputs/locked_methods.csv').rename(columns={'type':'family'})
old=old.assign(lock='previous_locked',target='own_abs')[k+['family','target','lock','dev_ic']]
W=pd.concat([W,old],ignore_index=True)
Z=S.merge(W,on=k); Z.to_csv('locked_results.csv.gz',index=False,compression='gzip')
latest=pd.concat([pd.read_parquet(p) for p in Path('.').glob('*_latest.parquet')])
chosen=W[(W.lock.isin(['overall_best','previous_locked']))]
a=latest.merge(chosen,on=k);a['rank_all']=a.groupby(['universe','reference','target','lock','family']).score.rank(ascending=False,method='min')
a.to_csv('locked_latest.csv.gz',index=False,compression='gzip')
a[a.diagnostic].to_csv('locked_latest_diagnostics.csv',index=False)
# Pairwise test IC differences for locked methods versus best ordinary beta on same reference & target.
A=[]
# Cache origin series by reference, universe, horizon and configuration.
cache={k:g.set_index('origin')[[t+'_ic' for t in ['equal_abs','equal_residual','own_abs','own_residual']]] for k,g in R[R.origin>=2011].groupby(['universe','reference','horizon','lookback','frequency','q','metric'],sort=False)}
for (ref,target),g in W.groupby(['reference','target']):
 ctrl=g[(g.family=='ordinary_beta')&(g.lock=='family_best')]
 if len(ctrl)!=1:continue
 cv=ctrl.iloc[0]
 for _,v in g.iterrows():
  if v.lock not in ['overall_best','family_best','previous_locked']:continue
  for uname in R.universe.unique():
   for h in [1,3,5]:
    def series(w):
     z=cache.get((uname,ref,h,w.lookback,w.frequency,w.q,w.metric))
     return z[target+'_ic'] if z is not None else pd.Series(dtype=float)
    d=(series(v)-series(cv)).dropna();non=d[(d.index-2011)%h==0]
    se=non.std()/np.sqrt(len(non)) if len(non)>1 else np.nan;crit=t.ppf(.975,len(non)-1) if len(non)>1 else np.nan
    A.append((uname,ref,target,v.metric,v.lookback,v.frequency,v.q,h,len(d),d.mean(),len(non),non.mean(),non.mean()-crit*se,non.mean()+crit*se))
pd.DataFrame(A,columns=['universe','reference','target','metric','lookback','frequency','q','horizon','paired_origins','mean_ic_difference','nonoverlap_n','nonoverlap_mean','lo95','hi95']).to_csv('paired_vs_beta.csv',index=False)
print('OVERALL LOCKS')
print(W[(W.lock=='overall_best')&W.target.isin(['equal_abs','equal_residual'])].to_string(index=False))
print('TEST')
print(Z[(Z.split=='reused_test')&(Z.universe=='SP500')&(Z.lock.isin(['overall_best','previous_locked']))&(Z.target.isin(['equal_abs','equal_residual','own_abs']))][['reference','target','lock','metric','lookback','frequency','q','horizon','equal_abs_ic','equal_residual_ic','own_abs_ic','own_residual_ic','equal_abs_top','growth_top','neg_vol_top','downside_reduction_top','persistence','positive_hit']].to_string(index=False))
# Descriptive robustness across non-overlapping origin eras (forward windows may overlap era boundary).
b=R.merge(W[W.lock.isin(['overall_best','previous_locked'])],on=k)
b['origin_era']=pd.cut(b.origin,[1979,1998,2010,2015,2020,2025],labels=['1980-1998','1999-2010','2011-2015','2016-2020','2021-2025'])
era=['universe','reference','target','lock','metric','lookback','frequency','q','horizon','origin_era']
q=b.groupby(era,observed=True);o=q[fields].mean();o['origins']=q.size();o.reset_index().to_csv('locked_subperiods.csv.gz',index=False,compression='gzip')

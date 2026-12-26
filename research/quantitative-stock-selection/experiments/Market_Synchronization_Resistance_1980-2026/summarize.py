from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
P=Path('.')
R=pd.concat([pd.read_parquet(p) for p in sorted(P.glob('*_results.parquet'))],ignore_index=True)
K=['universe','lookback','horizon','alignment','window','sync_measure','q','regime','metric']
F=['median_train_weeks','n_scored','n_future','common_corr_ic','common_beta_ic','common_risk_ic','growth_ic','own_corr_ic','persistence','top_future_corr','top_future_risk','top_future_return','top_observed','top_selected']
S=[]
for split,a in [('development',R[R.origin+R.horizon<=2011]),('reused_test',R[R.origin>=2011]),('full',R)]:
 g=a.groupby(K,sort=False);z=g[F].mean();z['origins']=g.size()
 for target in ['common_corr_ic','common_risk_ic','persistence','own_corr_ic']:z[target+'_origins']=g[target].count()
 z['split']=split;S.append(z.reset_index())
S=pd.concat(S,ignore_index=True);S.to_csv('method_summary.csv.gz',index=False,compression='gzip')
# Historical development: lock using mean per horizon, >=5 valid origin ICs at each horizon.
keys=['lookback','alignment','window','sync_measure','q','regime','metric']
dev=S[(S.universe=='SP500')&(S.split=='development')].copy();locks=[]
for target in ['common_corr_ic','common_risk_ic']:
 d=dev[dev[target+'_origins']>=5];z=d.groupby(keys)[target].agg(['mean','count']).reset_index();z=z[z['count']==3].sort_values('mean',ascending=False)
 z['family']=np.where(z.window>0,'conditional',np.where(z.sync_measure=='ordinary','ordinary','previous'))
 # best and weakest in conditional, best ordinary, previous all
 for typ,g in z.groupby(['alignment','regime','family']):
  if typ[2]=='previous':g=g.assign(lock='previous')
  else:
   g=pd.concat([g.head(1).assign(lock='best_dev'),g.tail(1).assign(lock='weakest_dev')]) if typ[2]=='conditional' else g.head(1).assign(lock='best_dev')
  locks.append(g.assign(target=target))
W=pd.concat(locks,ignore_index=True);W.to_csv('development_locks.csv',index=False)
Z=S.merge(W,on=keys);Z.to_csv('locked_results.csv.gz',index=False,compression='gzip')
# Matched differences: compare all configurations to ordinary correlation/covariance, matching origin/L/align/regime/horizon
index=['universe','origin','lookback','horizon','alignment','regime']
a=R[R.origin>=2011].copy()
for field,control,col in [('common_corr_ic','ordinary_neg_corr','corr_lift'),('common_risk_ic','ordinary_neg_cov','risk_lift')]:
 b=a[a.metric==control][index+[field]].rename(columns={field:'baseline'})
 a=a.merge(b,on=index,how='left');a[col]=a[field]-a.baseline;a.drop(columns='baseline',inplace=True)
T=a[a.universe=='SP500'];T=T[(T.origin-2011)%T.horizon==0]
out=[]
for field in ['common_corr_ic','common_risk_ic','persistence','corr_lift','risk_lift']:
 q=T
 if field.endswith('lift') or field=='persistence':q=q[q.window>0]
 z=q.groupby(K,sort=False)[field].agg(['count','mean','std']).reset_index();z=z[z['count']>=3]
 z['se']=z['std']/np.sqrt(z['count']);crit=t.ppf(.975,z['count']-1);z['lo95']=z['mean']-crit*z.se;z['hi95']=z['mean']+crit*z.se;z['p']=2*t.sf(np.abs(z['mean']/z.se),z['count']-1);z['outcome']=field;out.append(z)
C=pd.concat(out,ignore_index=True)
def adjust(p,by=False):
 a=np.asarray(p,float);ok=np.isfinite(a);x=a[ok];n=len(x);i=np.argsort(x);q=x[i]*n/np.arange(1,n+1)
 if by:q*=np.sum(1/np.arange(1,n+1))
 v=np.full(len(a),np.nan);v[np.flatnonzero(ok)[i]]=np.minimum(1,np.minimum.accumulate(q[::-1])[::-1]);return v
C['q_BH']=adjust(C.p);C['q_BY']=adjust(C.p,True);C.to_csv('uncertainty_multiple_testing.csv.gz',index=False,compression='gzip')
AA=a.merge(W[W.lock=='best_dev'],on=keys)
AA.groupby(['universe','target','family','alignment','regime','window','sync_measure','q','metric','lookback','horizon'])[['corr_lift','risk_lift']].mean().reset_index().to_csv('locked_lifts.csv',index=False)
cv=pd.concat([pd.read_csv(p) for p in P.glob('*_curves.csv')]);cv['curve_lift']=cv.curve_null_rmse-cv.curve_rmse
cv[cv.origin>=2011].groupby(['universe','lookback','horizon','alignment','window','sync_measure'])[['q1','q2','q3','q4','q5','f_q1','f_q2','f_q3','f_q4','f_q5','curve_slope_ic','n_curve','curve_rmse','curve_null_rmse','curve_lift']].mean().reset_index().to_csv('curve_summary.csv',index=False)
coverage=pd.concat([pd.read_csv(p) for p in P.glob('*_coverage.csv') if '_state_' not in p.name]);coverage.to_csv('coverage.csv',index=False)
print('ROWS',len(R),'tests',len(C),'valid p',C.p.notna().sum());print(C.assign(positive=(C.q_BY<.05)&(C['mean']>0),negative=(C.q_BY<.05)&(C['mean']<0)).groupby('outcome')[['positive','negative']].sum().to_string())
print('LOCKED')
print(Z[(Z.universe=='SP500')&(Z.split=='reused_test')&(Z.lock=='best_dev')&(Z.regime=='all')][['target','alignment','family','lookback','window','sync_measure','q','metric','horizon','common_corr_ic','common_risk_ic','persistence','top_future_corr','top_future_risk']].round(4).to_string(index=False))
# Jan 2026 ranks, only development-locked conditional methods; diagnostics remain separate
latest=pd.concat([pd.read_parquet(p) for p in P.glob('*_latest.parquet')],ignore_index=True)
out=[]
for _,v in W[(W.family=='conditional')&(W.lock=='best_dev')].iterrows():
 z=latest
 for key in ['lookback','alignment','window','sync_measure','q','regime']:z=z[z[key]==v[key]]
 z=z.copy();z['score']=z[v.metric];z['metric']=v.metric;z['target']=v.target
 z['rank']=z.groupby('universe').score.rank(ascending=False,method='min');out.append(z)
if out:pd.concat(out).to_csv('latest_locked_rankings.csv.gz',index=False,compression='gzip')

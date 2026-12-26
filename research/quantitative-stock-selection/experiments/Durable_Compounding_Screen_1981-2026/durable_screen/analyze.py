from screen import *
from itertools import product
# Rules: 5/7/10-year alone; dual 5 & 10 AND/OR, and long pass + recent nonnegative.
def masks(a,cohort):
 for l,t in product(L,T):
  hist=a[f'sharpe{l}'].notna().to_numpy()
  if cohort=='common10':hist&=a.sharpe10.notna().to_numpy()&a.sharpe5.notna().to_numpy()&a.sharpe7.notna().to_numpy()
  pass_=a[f'sharpe{l}'].ge(t).to_numpy()&hist
  yield f'{l}y_{t:g}','sharpe',hist,pass_
  k=pass_.sum()
  for m in M[1:]:
   # High score retained; ticker stable tie break (input sorted).
   idx=np.flatnonzero(hist);v=a[f'{m}{l}'].to_numpy()[idx];rank=idx[np.argsort(-np.nan_to_num(v,nan=-np.inf),kind='stable')];p=np.zeros(len(a),bool);p[rank[:k]]=True
   yield f'{l}y_{t:g}',m,hist,p
 if cohort=='common10':
  hist=a[['sharpe5','sharpe7','sharpe10']].notna().all(axis=1).to_numpy()
  for t in T:
   s5=a.sharpe5.ge(t).to_numpy();s10=a.sharpe10.ge(t).to_numpy()
   for name,ok in [('AND',s5&s10),('OR',s5|s10),('recent_nonnegative',s10&a.sharpe5.ge(0).to_numpy())]:
    yield f'{name}_{t:g}','sharpe',hist,ok&hist
def analyze(u):
 a=pd.read_parquet(O/f'{u}_stock_year.parquet');annual=[];forward=[];states=[]
 for y,g in a.groupby('year',sort=True):
  for cohort in ['available','common10']:
   for rule,method,eligible,passed in masks(g,cohort):
    n=eligible.sum();k=passed.sum();annual.append((u,y,cohort,rule,method,len(g),n,k))
    if method=='sharpe':states.extend(zip([u]*n,[y]*n,[cohort]*n,[rule]*n,g.ticker.to_numpy()[eligible],passed[eligible]))
    if n==0:continue
    for h in H:
     if y+h>2026:continue
     x=g[f'f{h}'].to_numpy();obs=eligible&np.isfinite(x);end=g[f'endpoint{h}'].fillna(False).to_numpy(bool);unc=g[f'uncertain{h}'].fillna(False).to_numpy(bool);ex=g[f'exit{h}'].fillna(False).to_numpy(bool)
     for mode in ['proxy','complete','loss']:
      good=obs.copy();v=x.copy()
      if mode=='complete':good&=end
      elif mode=='loss':v[unc]=-1
      if not good.any():continue
      # Future strong = top quintile by rank within same eligible origin cohort; ties counted at cutoff.
      strong=good&(v>=np.quantile(v[good],.8));aok=good&passed;rej=good&~passed
      def dist(mask):
       w=v[mask];return (len(w),w.sum(),np.median(w) if len(w) else np.nan,np.quantile(w,.1) if len(w) else np.nan,np.quantile(w,.9) if len(w) else np.nan)
      forward.append((u,y,cohort,rule,method,h,mode,int(strong.sum()),int((strong&rej).sum()),int((good&(v>=.10)).sum()),int((rej&(v>=.10)).sum()),int((good&unc).sum()),int((good&ex).sum()),*dist(aok),*dist(rej)))
 cols=['universe','year','cohort','rule','method','members','eligible','passed'];an=pd.DataFrame(annual,columns=cols);an.to_csv(O/f'{u}_annual_screen.csv',index=False)
 f=pd.DataFrame(forward,columns=['universe','year','cohort','rule','method','horizon','mode','strong','false_neg','tenpct','tenpct_rej','uncertain','membership_exit','n_pass','sum_pass','median_pass','p10_pass','p90_pass','n_rej','sum_rej','median_rej','p10_rej','p90_rej']);f.to_parquet(O/f'{u}_forward_by_year.parquet',index=False)
 st=pd.DataFrame(states,columns=['universe','year','cohort','rule','ticker','pass']);st.to_parquet(O/f'{u}_states.parquet',index=False)
 # consecutive annual eligible member transitions, recovery spells conditional on observed rejection followed by failure/passage.
 out=[];rec=[]
 for (cohort,rule),s in st.groupby(['cohort','rule']):
  p=s.pivot(index='year',columns='ticker',values='pass').reindex(range(1981,2027));a=p.to_numpy(dtype=float);x=a[:-1];y=a[1:];good=np.isfinite(x)&np.isfinite(y);fail=good&(x==0);pas=good&(x==1)
  out.append((u,cohort,rule,int(good.sum()),float((good&(x==y)).sum()/max(1,good.sum())),float((pas&(y==1)).sum()/max(1,pas.sum())),float((fail&(y==1)).sum()/max(1,fail.sum()))))
  # incident rejection spell: previous observation passed, or new observation (left-censored recorded separately)
  for j in range(a.shape[1]):
   for i in range(1,len(a)):
    if a[i,j]!=0 or a[i-1,j]!=1:continue
    k=i+1
    while k<len(a) and a[k,j]==0:k+=1
    recovered=k<len(a) and a[k,j]==1;rec.append((u,cohort,rule,p.columns[j],1981+i,k-i if recovered else k-i-1,recovered))
 pd.DataFrame(out,columns=['universe','cohort','rule','adjacent_pairs','same','pass_persistence','one_year_recovery']).to_csv(O/f'{u}_persistence.csv',index=False)
 pd.DataFrame(rec,columns=['universe','cohort','rule','ticker','start_year','years','recovered']).to_csv(O/f'{u}_recovery_spells.csv',index=False)
 print(u,'screen summary',len(f),flush=True)
def summary(u):
 a=pd.read_csv(O/f'{u}_annual_screen.csv');f=pd.read_parquet(O/f'{u}_forward_by_year.parquet');res=[]
 rng=np.random.default_rng(20261225)
 for split in ['all','development','validation']:
  for (cohort,rule,method),g in a.groupby(['cohort','rule','method']):
   g=g[g.year<=2025]
   if split=='development':g=g[g.year<=2005]
   if split=='validation':g=g[g.year>=2006]
   n=g.eligible.sum();res.append((u,split,cohort,rule,method,len(g),g.members.sum(),n,g.passed.sum(),(n-g.passed.sum())/n if n else np.nan,g.passed.mean(),g.passed.min(),(g.passed<50).sum()))
 pd.DataFrame(res,columns=['universe','split','cohort','rule','method','years','member_years','eligible_years','passed_years','rejection_rate','mean_pass','min_pass','under50_years']).to_csv(O/f'{u}_workload.csv',index=False)
 res=[]
 for split in ['all','development','validation']:
  z=f
  if split=='development':z=f[f.year+f.horizon-1<=2005]
  if split=='validation':z=f[f.year>=2006]
  for key,g in z.groupby(['cohort','rule','method','horizon','mode'],sort=False):
   g=g.sort_values('year');n=len(g);strong=g.strong.sum();fn=g.false_neg.sum();p=g.n_pass.sum();r=g.n_rej.sum();vals=g[['strong','false_neg','n_pass','sum_pass','n_rej','sum_rej']].to_numpy(float);blo=min(n,max(3,key[3]));bidx=(rng.integers(0,n,size=(250,int(np.ceil(n/blo)),1))+np.arange(blo))%n;bs=vals[bidx.reshape(250,-1)[:,:n]].sum(1)
   with np.errstate(divide='ignore',invalid='ignore'):
    fnci=np.nanquantile(bs[:,1]/bs[:,0],[.025,.975]);diffci=np.nanquantile(bs[:,3]/bs[:,2]-bs[:,5]/bs[:,4],[.025,.975]) if p and r else [np.nan,np.nan]
   res.append((u,split,*key,n,int(p),int(r),int(strong),fn/strong if strong else np.nan,*fnci,g.tenpct_rej.sum()/g.tenpct.sum() if g.tenpct.sum() else np.nan,g.sum_pass.sum()/p if p else np.nan,g.sum_rej.sum()/r if r else np.nan,*diffci,g.median_pass.median(),g.median_rej.median(),g.p10_pass.median(),g.p90_pass.median(),g.p10_rej.median(),g.p90_rej.median(),int(g.uncertain.sum()),int(g.membership_exit.sum())))
 pd.DataFrame(res,columns=['universe','split','cohort','rule','method','horizon','mode','years','n_pass','n_rej','n_strong','false_negative_rate','fn_low','fn_high','fn_10pct','mean_pass','mean_rej','diff_low','diff_high','median_annual_median_pass','median_annual_median_rej','median_annual_p10_pass','median_annual_p90_pass','median_annual_p10_rej','median_annual_p90_rej','uncertain','membership_exit']).to_csv(O/f'{u}_forward_summary.csv',index=False)
if __name__=='__main__':
 for u in ['SP','World']:analyze(u);summary(u)

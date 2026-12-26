from common import *
from itertools import product
L=[3,5,7,10];H=[1,3,5,10];TH=[0,.03,.05,.08,.10,.15]
def annual(u):
 D,names,px,A=load(u);prior=pd.read_parquet(I/f'{u}_stock_year.parquet');out=[]
 for y in range(1981,2027):
  d=D.searchsorted(f'{y}-01-01');ids=np.flatnonzero(A[d]);a=pd.DataFrame({'year':y,'ticker':names[ids]})
  for l in L:
   lo=D.searchsorted(f'{y-l}-01-01');z=np.log(px[lo:d][:,ids]);end,b=fit(z);a[f'g{l}']=b*252
   if l==5:
    _,b=fit(z,np.exp2((np.arange(len(z))-len(z)+1)/(252*2)));a['adaptive5']=b*252
    d0=D.searchsorted(f'{y-2}-01-01');lo0=D.searchsorted(f'{y-7}-01-01');_,b=fit(np.log(px[lo0:d0][:,ids]));a['stale5']=b*252
  out.append(a)
 x=pd.concat(out);a=x.merge(prior,on=['year','ticker'],validate='one_to_one');assert len(a)==len(prior);a.to_parquet(O/f'{u}_growth_scores.parquet',index=False);return a
def masks(g,common):
 hist=np.isfinite(g[[f'g{l}' for l in L]]).all(axis=1).to_numpy()
 for l,t in product(L,TH):
  v=g[f'g{l}'].to_numpy();ok=np.isfinite(v)&(hist if common else True);yield f'{l}y_{t:g}',ok,ok&(v>=t)
 if not common:return
 v=g[[f'g{l}' for l in L]].to_numpy()
 for t in TH:
  yield f'all_{t:g}',hist,hist&(v>=t).all(1)
  yield f'majority_{t:g}',hist,hist&((v>=t).sum(1)>=3)
  yield f'either3_10_{t:g}',hist,hist&((v[:,0]>=t)|(v[:,3]>=t))
 for gap in [.05,.10,.20]:
  yield f'deterioration_{gap:g}',hist,hist&(v[:,3]>=0)&(v[:,0]>=v[:,3]-gap)
  yield f'agreement_{gap:g}',hist,hist&(v.min(1)>=0)&(np.ptp(v,axis=1)<=gap)
 for t in TH:
  h=hist&np.isfinite(g.adaptive5)&np.isfinite(g.stale5)
  for m in ['g5','adaptive5','stale5']:yield f'matched_{m}_{t:g}',h,h&(g[m].to_numpy()>=t)
  # same count as OLS for adaptive and stale comparison
  k=(h&(g.g5.to_numpy()>=t)).sum()
  for m in ['adaptive5','stale5','sharpe5','cagr5']:
   v=g[m].to_numpy();hh=h&np.isfinite(v);idx=np.flatnonzero(hh);p=np.zeros(len(g),bool);p[idx[np.argsort(-v[idx],kind='stable')[:min(k,len(idx))]]]=True
   yield f'rankmatch_{m}_{t:g}',hh,p
def assess(u,a):
 workload=[];forward=[];states=[]
 for y,g in a.groupby('year'):
  for common in [False,True]:
   for rule,h,p in masks(g,common):
    n=h.sum();k=p.sum();workload.append((u,y,common,rule,len(g),n,k));states.extend((u,y,common,rule,z,bool(v)) for z,v in zip(g.ticker[h],p[h]))
    for horizon in H:
     if y+horizon>2026:continue
     v=g[f'f{horizon}'].to_numpy();obs=h&np.isfinite(v);unc=g[f'uncertain{horizon}'].eq(True).to_numpy()
     for mode in ['proxy','endpoint','loss']:
      z=v.copy();o=obs.copy()
      if mode=='endpoint':o&=~unc
      if mode=='loss':z[unc]=-1
      if not o.any():continue
      strong=o&(z>=np.quantile(z[o],.8));p1=o&p;r=o&~p
      def dist(m):
       x=z[m];return len(x),x.sum(),np.median(x) if len(x) else np.nan
      forward.append((u,y,common,rule,horizon,mode,int(strong.sum()),int((strong&r).sum()),int((o&unc).sum()),*dist(p1),*dist(r)))
 w=pd.DataFrame(workload,columns=['universe','year','common','rule','members','eligible','passed']);w.to_csv(O/f'{u}_growth_workload.csv',index=False)
 f=pd.DataFrame(forward,columns=['universe','year','common','rule','horizon','mode','strong','false_neg','uncertain','n_pass','sum_pass','median_pass','n_rej','sum_rej','median_rej']);f.to_parquet(O/f'{u}_growth_forward.parquet',index=False)
 s=pd.DataFrame(states,columns=['universe','year','common','rule','ticker','pass']);s.to_parquet(O/f'{u}_growth_states.parquet',index=False)
 p=s.merge(s.assign(year=s.year+1),on=['universe','year','common','rule','ticker'],suffixes=('_now','_prev'));p['same']=p.pass_now==p.pass_prev;p['recovered']=p.pass_now&~p.pass_prev;p['prior_failed']=~p.pass_prev
 p.groupby(['universe','common','rule']).agg(pairs=('same','size'),same=('same','mean'),recovered=('recovered','sum'),prior_failed=('prior_failed','sum')).to_csv(O/f'{u}_growth_persistence.csv')
 result=[]
 for split in ['all','dev','val']:
  ff=f if split=='all' else f[f.year+f.horizon-1<=2005] if split=='dev' else f[f.year>=2006]
  for key,z in ff.groupby(['common','rule','horizon','mode']):
   z=z.sort_values('year');n=z.n_pass.sum();r=z.n_rej.sum();sn=z.strong.sum();fn=z.false_neg.sum()
   # yearly excess false-negative rate above a random rejection rate; sign means worse than random.
   delta=z.false_neg/z.strong-z.n_rej/(z.n_pass+z.n_rej);m,lo,hi,pv=block_stats(delta,max(3,key[2]))
   result.append((u,split,*key,len(z),n,r,fn/sn if sn else np.nan,z.sum_pass.sum()/n if n else np.nan,z.sum_rej.sum()/r if r else np.nan,m,lo,hi,pv,z.uncertain.sum()))
 out=pd.DataFrame(result,columns=['universe','split','common','rule','horizon','mode','years','n_pass','n_rej','fnr','mean_pass','mean_rej','fnr_minus_random_yearmean','lo','hi','p','uncertain']);out['BY']=np.nan
 for k,g in out.groupby(['split','common','mode']):out.loc[g.index,'BY']=by(g.p)
 out.to_csv(O/f'{u}_growth_summary.csv',index=False);print(u,'growth complete',flush=True)
if __name__=='__main__':
 verify()
 for u in ['SP','World']:assess(u,annual(u))

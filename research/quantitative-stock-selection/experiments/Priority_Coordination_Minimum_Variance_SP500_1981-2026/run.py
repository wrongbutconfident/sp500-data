"""Matched, annual priority-constrained min covariance portfolio test."""
from pathlib import Path
import ctypes as ct, json, hashlib, subprocess, argparse,platform
import numpy as np,pandas as pd,pyarrow
from eligibility import hashfile,load_qualifications
HERE=Path(__file__).resolve().parent;O=HERE/'results';I=HERE/'inputs'
LOOKBACKS=[1,2,3,5,10]; COSTS=[0,10,25,50]
EVENTS=['corr','event_beta','adverse','union','intersection','ordinary_event_beta']
MODELS=['unrestricted']+EVENTS+['ordinary_annual_beta']+['random_'+k for k in EVENTS]
FIELDS=['gross_factor','exit_turn','trade_turn','holdings','cash','stale','assessment','reset','missing','frozen','forced_exit','exit_no_quote','swaps','fills','eligibility_kicks','persistence_pending','threshold_rejected','predicted_relative_variance_reduction','swap_cap_hit','selected_count']
def setup(root):
 hashes={'prices.parquet':'f0a4a3f656cd9b2e22b5b9ef2eb1b83dc1181ca9767ec7fa01fba3563b0f2a4e','no_trade_days.csv':'b02752ed51a1fa7b19b0f90771e28cc87a9e546da1e87d8fd559d669da383821','coord/inputs/membership.parquet':'24b0c3f6aaf82765e58d7567ac596a2dc1a1170331b3ec38ec512908a116d241','coord/inputs/benchmark_returns.parquet':'c78b2068d03155076dbf15638fc2cee59096160f6683bbe5c32294efea69661c'}
 for f,h in hashes.items():assert hashfile(root/f)==h,f
 old=json.loads((I/'old_manifest.json').read_text())
 for f in ['calendar_rf.csv','cap_weighted_total_return.csv']:assert hashfile(I/f)==old['prior_inputs'][f]
 cal=pd.read_csv(I/'calendar_rf.csv',parse_dates=['dt']);dates=pd.DatetimeIndex(cal.dt)
 mem=pd.read_parquet(root/'coord/inputs/membership.parquet');names=np.array(sorted(mem.ticker.unique()));ix={t:i for i,t in enumerate(names)};N=len(names)
 p=pd.read_parquet(root/'prices.parquet',columns=['ticker','date','adj_close','source'],filters=[('ticker','in',names.tolist())])
 no=pd.read_csv(root/'no_trade_days.csv',parse_dates=['date']);p=p.merge(no[['ticker','date']].drop_duplicates().assign(flag=True),on=['ticker','date'],how='left')
 p=p[p.flag.isna()&p.adj_close.gt(0)&np.isfinite(p.adj_close)&p.source.ne('carried-patch')&p.date.isin(dates)];assert not p.duplicated(['date','ticker']).any()
 px=p.pivot(index='date',columns='ticker',values='adj_close').reindex(index=dates,columns=names).to_numpy(copy=True);del p,no
 active=np.zeros(px.shape,dtype=np.uint8)
 for v in mem.itertuples():
  lo=dates.searchsorted(v.start);hi=len(dates) if pd.isna(v.end) else dates.searchsorted(v.end);active[lo:hi,ix[v.ticker]]=1
 ret=np.full_like(px,np.nan);ret[1:]=px[1:]/px[:-1]-1
 good=np.ascontiguousarray(np.isfinite(px),dtype=np.uint8);fac=np.ones_like(px);last=np.full(N,np.nan)
 for d in range(len(px)):
  valid=good[d].astype(bool);obs=valid&np.isfinite(last);fac[d,obs]=px[d,obs]/last[obs];last[valid]=px[d,valid]
 del px
 rf=cal.rf.to_numpy(); b=pd.read_parquet(root/'coord/inputs/benchmark_returns.parquet').reindex(dates)
 return dates,names,active,ret,good,np.ascontiguousarray(fac),rf,b,hashes
def library():
 subprocess.run(['g++','-O3','-shared','-fPIC',str(HERE/'engine.cpp'),'-o',str(HERE/'engine.so')],check=True)
 lib=ct.CDLL(str(HERE/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p]
 lib.select_priority.argtypes=[ct.c_int,dp,bp,ip];lib.select_priority.restype=None
 lib.execute.argtypes=[ct.c_void_p,dp,bp,bp,bp,ct.c_int,ip,dp,ip];lib.execute.restype=None
 return lib
def priority_masks(f,names,date,ids,ret,d,dates,b,lb):
 names=names[ids];f=f.reindex(names);out={}
 for k in EVENTS:out[k]=(f[k]<date).fillna(False).to_numpy()
 # One-year trailing OLS beta on published frozen prior-member EW benchmark; same priority cardinality as event_beta.
 lo=dates.searchsorted(pd.Timestamp(date.year-1,1,1));z=ret[lo:d,ids];m=b.equal.iloc[lo:d].to_numpy();valid=np.isfinite(m)
 v=m[valid];x=z[valid];cov=((x-x.mean(0))*(v-v.mean())[:,None]).sum(0);bet=cov/((v-v.mean())**2).sum()
 n=int(out['event_beta'].sum());ordr=np.argsort(bet,kind='stable');mask=np.zeros(len(ids),bool);mask[ordr[:n]]=True;out['ordinary_annual_beta']=mask
 # Stable common per-year permutation, independently seeded by model, not outcome or lookback.
 for k,model in enumerate(EVENTS):
  n=int(out[model].sum());rng=np.random.default_rng(7919+date.year*101+k)
  # random keys from full historical IDs, enabling consistent randomness across lookbacks
  keys=rng.random(100000)[ids];order=np.argsort(keys,kind='stable');mask=np.zeros(len(ids),bool);mask[order[:n]]=True;out['random_'+model]=mask
 out['unrestricted']=np.zeros(len(ids),bool)
 return out
def main(root):
 f,intervals=load_qualifications(root)
 dates,names,A,ret,G,F,rf,b,hashes=setup(root);lib=library()
 start=dates.searchsorted('1981-01-01');dd=dates[start:];years=dd.year.to_numpy();assert np.isfinite(rf[start:]).all()
 starts=np.r_[True,dates.year[1:]!=dates.year[:-1]]
 paths={};hold=[];elig=[];exits=[];N=len(names);K=len(MODELS)
 for lb in LOOKBACKS:
  print('lookback',lb,flush=True);ctx=lib.create(N,K);p=np.zeros((len(dd),K,20));targets=np.full((K,50),-1,np.int32);buf=np.zeros((K,20));support=np.full_like(targets,-1);prev=[set() for _ in MODELS]
  for d in range(start,len(dates)):
   if starts[d]:
    date=dates[d];lo=dates.searchsorted(pd.Timestamp(date.year-lb,1,1));ids=np.flatnonzero(A[d]);raw=ret[lo:d,ids];ok=np.isfinite(raw).all(0)&(np.nan_to_num(raw).std(0)>1e-7);ids=ids[ok].astype(np.int32);assert len(ids)>0
    Q=np.ascontiguousarray(np.cov(ret[lo:d,ids],rowvar=False)*252)
    masks=priority_masks(f,names,date,ids,ret,d,dates,b,lb)
    # independently ensure existing correlation priority has exact interval membership.
    cor=set(intervals.loc[(intervals.eligible_start<=date)&(intervals.eligible_end_inclusive>=date),'ticker'])
    assert set(names[ids[masks['corr']]])==cor&set(names[ids])
    for j,model in enumerate(MODELS):
     mask=np.ascontiguousarray(masks[model],dtype=np.uint8);local=np.full(50,-1,np.int32);lib.select_priority(len(ids),Q,mask,local)
     loc=local[local>=0];targets[j]=-1;targets[j,:len(loc)]=ids[loc]
     k=min(50,len(ids));assert len(loc)==k and len(set(loc))==k
     prior_count=int(mask[loc].sum());assert prior_count==min(k,int(mask.sum()))
     qq=Q[np.ix_(loc,loc)];var=qq.mean()
     elig.append(dict(model=model,lookback=lb,date=date,roster=int(A[d].sum()),eligible=len(ids),priority_available=int(mask.sum()),priority_selected=prior_count,backfill_selected=k-prior_count,selected=k,estimated_vol=np.sqrt(var)))
     for ii,t in enumerate(loc):hold.append(dict(model=model,lookback=lb,date=date,ticker=names[ids[t]],priority=bool(mask[t]),weight=1/k,cov_with_portfolio=qq[ii].mean(),variance_share=qq[ii].mean()/k/var))
   lib.execute(ctx,F[d],G[d],G[d-1],A[d],int(starts[d]),targets,buf,support);p[d-start]=buf
   assert np.isfinite(buf).all() and (buf[:,0]>0).all()
   for j,model in enumerate(MODELS):
    S=set(support[j][support[j]>=0]);assert all(A[d,list(S)]) and len(S)==int(buf[j,19])
    if not starts[d]:
     assert S<=prev[j]
     for k in prev[j]-S:exits.append((model,lb,dates[d],names[k],bool(G[d,k])))
    prev[j]=S
  lib.destroy(ctx)
  for j,model in enumerate(MODELS):paths[f'{model}__{lb}']=p[:,j].copy()
  print('completed',lb,flush=True)
 pd.DataFrame(hold).to_parquet(O/'annual_holdings.parquet',index=False);pd.DataFrame(elig).to_csv(O/'eligibility.csv',index=False);pd.DataFrame(exits,columns=['model','lookback','date','ticker','quote']).to_csv(O/'removals.csv',index=False)
 np.savez_compressed(O/'daily_paths.npz',dates=dd.to_numpy(),fields=FIELDS,**paths)
 metrics(dd,years,rf[start:],b.iloc[start:],paths)
 (O/'audit.json').write_text(json.dumps(dict(source_hashes=hashes,calendar_sha256=hashfile(I/'calendar_rf.csv'),engine_sha256=hashfile(HERE/'engine.cpp'),prior_engine_sha256=hashfile(HERE/'prior_engine.cpp'),lookbacks=LOOKBACKS,models=MODELS,costs=COSTS,years=[1981,2025],provisional_cutoff=str(dd[-1].date()),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__),portfolios=len(paths),annual_holdings=len(hold),annual_selections=len(elig)),indent=2)+'\n')
def metrics(dd,years,rf,b,paths):
 periods=[('full',1981,2025),('cap_common',1989,2025),('1981-1994',1981,1994),('1995-2009',1995,2009),('2010-2025',2010,2025),('2026_YTD',2026,2026)]
 summaries=[];annual=[];daily={}
 def evaluate(model,lb,c,x,turn,p=None):
  daily[f'{model}__{lb}__{c}']=x
  for y in range(1981,2027):
   m=years==y;z=x[m];annual.append(dict(model=model,lookback=lb,cost_bps=c,year=y,return_=np.prod(1+z)-1 if np.isfinite(z).all() else np.nan,oneway_turnover=turn[m].sum()/2 if p is not None else np.nan))
  for tag,lo,hi in periods:
   m=(years>=lo)&(years<=hi);z=x[m];ex=z-rf[m];ny=hi-lo+1
   if not len(z) or not np.isfinite(z).all():continue
   w=np.cumprod(np.r_[1.,1+z]);draw=w/np.maximum.accumulate(w)-1;under=draw[1:]<-1e-12;run=long=0
   for v in under:run=run+1 if v else 0;long=max(long,run)
   downside=np.sqrt(np.mean(np.minimum(ex,0)**2))
   summaries.append(dict(model=model,lookback=lb,cost_bps=c,period=tag,years=ny,cagr=w[-1]**(1/ny)-1 if hi<2026 else np.nan,total_return=w[-1]-1,vol=z.std(ddof=1)*np.sqrt(252),sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),sortino=ex.mean()/downside if downside==0 else ex.mean()/downside*np.sqrt(252),drawdown=draw.min(),fraction_underwater=under.mean(),longest_underwater_days=long,oneway_turnover=turn[m].sum()/2/ny if p is not None else np.nan,mean_holdings=p[m,3].mean() if p is not None else np.nan,cash=p[m,4].mean() if p is not None else np.nan,stale=p[m,5].mean() if p is not None else np.nan,forced_exits=p[m,10].sum() if p is not None else np.nan,unquoted_exits=p[m,11].sum() if p is not None else np.nan))
 for name,p in paths.items():
  model,lb=name.split('__');lb=int(lb)
  for c in COSTS:
   x=p[:,0]*(1-c/10000*p[:,1])*(1-c/10000*p[:,2])-1;evaluate(model,lb,c,x,p[:,1]+p[:,2],p)
 for k in ['equal','cap']:evaluate(k+'_daily',0,0,b[k].to_numpy(),np.zeros(len(dd)))
 cap=pd.read_csv(I/'cap_weighted_total_return.csv').set_index('year').annual_return
 for tag,lo,hi in periods:
  if hi>=2026:continue
  z=cap.reindex(range(lo,hi+1))
  if z.notna().all():summaries.append(dict(model='cap_annual',lookback=0,cost_bps=0,period=tag,years=hi-lo+1,cagr=np.prod(1+z)**(1/(hi-lo+1))-1,total_return=np.prod(1+z)-1))
 pd.DataFrame(summaries).to_csv(O/'summary.csv',index=False);pd.DataFrame(annual).to_csv(O/'annual.csv',index=False);pd.DataFrame(daily,index=dd).rename_axis('date').to_parquet(O/'daily_net_returns.parquet',compression='zstd')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE.parent);a=p.parse_args();main(a.root.resolve())

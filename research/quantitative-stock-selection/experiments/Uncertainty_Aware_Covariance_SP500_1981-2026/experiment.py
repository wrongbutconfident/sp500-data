"""Joint covariance distribution, causal probe calibration, uncertainty-aware integer portfolio."""
from pathlib import Path
import sys,ctypes as ct,subprocess,json,hashlib,platform
import numpy as np,pandas as pd,pyarrow
ROOT=Path(__file__).resolve().parent.parent;H=Path(__file__).resolve().parent;O=H/'results'
sys.path.insert(0,str(ROOT/'priority'));import run as previous
LOOKBACKS=[2,3,5]; MODELS=['historical','monthly_corr','bootstrap_mean','bootstrap_sd05','bootstrap_sd1','calibrated_mean','calibrated_sd05','calibrated_sd1']; S=20;K=50
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def cov(x):return np.cov(x,rowvar=False)*252
def vol(x):return np.std(x,axis=0,ddof=1)*np.sqrt(252)
def select(lib,Q):
 Q=np.ascontiguousarray(Q);out=np.full(K,-1,np.int32);lib.select_priority(len(Q),Q,np.zeros(len(Q),np.uint8),out);return out[out>=0]
def library():
 subprocess.run(['g++','-O3','-shared','-fPIC',str(H/'optimizer.cpp'),'-o',str(H/'optimizer.so')],check=True)
 lib=ct.CDLL(str(H/'optimizer.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 lib.uncertainty_select.argtypes=[ct.c_int,ct.c_int,ct.c_int,dp,ip,ct.c_int,ct.c_double,ip];lib.uncertainty_select.restype=ct.c_double
 return lib
def objective(v,lam):return np.mean(v)+lam*np.std(v)
def risks(stack,ids):return stack[:,ids[:,None],ids].mean(axis=(1,2))
def choose(lib,stack,seeds,lam):
 n=stack.shape[1];k=min(K,n);out=np.full(k,-1,np.int32);seeds=np.ascontiguousarray(seeds,dtype=np.int32)
 obj=lib.uncertainty_select(n,len(stack),k,np.ascontiguousarray(stack),seeds,len(seeds),lam,out)
 actual=objective(risks(stack,out),lam)
 assert np.isclose(actual,obj,atol=1e-9);assert actual<=min(objective(risks(stack,x),lam) for x in seeds)+1e-9
 return out
def bootstrap(raw,scale,nblocks,seed):
 rng=np.random.default_rng(seed);n=len(raw);out=[]
 # Whole multivariate 21-session contiguous blocks, sampling starts with replacement. All estimates causal.
 for _ in range(S):
  st=rng.integers(0,n-20,size=nblocks);ix=(st[:,None]+np.arange(21)).ravel();q=cov(raw[ix]*scale);out.append(q)
 return np.asarray(out)
def calibrate(history,nblocks_default=12):
 # one summary per past completed year. Calibration is pragmatic moment matching, not posterior probability.
 old=history[-10:]
 if len(old)<5:return nblocks_default,0.,0.,len(old)
 # For relative cross-sectional errors, scale effective resample size by observed/estimated width ratio.
 sizes=[h['blocks']*(h['relative_boot']/max(h['relative_error'],1e-6))**2 for h in old if np.isfinite(h['relative_boot']) and h['relative_boot']>0]
 nb=int(np.clip(np.rint(np.median(sizes)) if sizes else nblocks_default,3,24))
 e=np.array([h['global_error'] for h in old]);center=float(np.mean(e));sigma=float(np.std(e,ddof=1))
 return nb,center,sigma,len(old)
def scales(history,base,probes,seed):
 nb,center,sigma,ny=calibrate(history)
 if ny<5:return np.ones(len(base)),0.
 # Extra shared scale variability: remove estimated bootstrap global log-risk dispersion in quadrature.
 r=np.log(np.maximum(np.array([risks(base,x) for x in probes]),1e-12));global_boot=np.std(np.median(r-r.mean(1)[:,None],axis=0),ddof=1)
 extra=np.sqrt(max(sigma*sigma-global_boot*global_boot,0.))
 # Deterministic historical empirical quantile samples, centered & standardized. Random common scaling is valid PSD.
 e=np.array([h['global_error'] for h in history[-10:]])
 z=np.quantile(e,(np.arange(len(base))+.5)/len(base));z=(z-z.mean())/max(z.std(),1e-12)
 rng=np.random.default_rng(seed);rng.shuffle(z)
 return np.exp(np.clip(center+extra*z,-3,3)),float(extra)
def dual_weights(v,lam):
 # mean+lambda*standard deviation is support function of L2 ball around uniform weights;
 # a nonnegative member of that ball yields valid PSD linear objective lower bound.
 s=len(v);w=np.ones(s)/s;sd=v.std()
 if lam<=0 or sd<1e-14:return w
 z=(v-v.mean())/(s*sd);a=lam
 if z.min()<0:a=min(a,-1/(s*z.min()))
 p=w+a*z;assert p.min()>-1e-12 and np.isclose(p.sum(),1) and np.linalg.norm(p-w)<=lam/np.sqrt(s)+1e-10
 return p
def lower_bound(Q,k,initial,maxit=120):
 # Convex relaxation 0<=w_i<=1/k, sum=1. Every tangent linear minimum bounds the global optimum.
 # Frank-Wolfe exact line steps preserve feasible iterates. Bound is valid even before convergence.
 n=len(Q);w=np.zeros(n);w[initial]=1/k;best=-np.inf
 for _ in range(maxit):
  g=Q@w;f=w@g;ids=np.argpartition(g,k-1)[:k];s=np.zeros(n);s[ids]=1/k
  gap=2*(w-s)@g;best=max(best,f-gap)
  if gap<1e-9:break
  d=s-w;den=d@Q@d
  step=np.clip(gap/(2*den),0,1) if den>1e-15 else 1.
  w+=step*d
 return max(0.,float(best)),float(w@Q@w)
def certificate(stack,ids,lam):
 u=risks(stack,ids);p=dual_weights(u,lam);Q=np.einsum('s,sij->ij',p,stack,optimize=True)
 lb,relax=lower_bound(Q,len(ids),ids)
 obj=objective(u,lam);assert lb<=obj+1e-9
 return lb,obj,relax
def probe_outcomes(forward,probes,raw,cal,year,lb,blocks):
 # Predeclared fixed probes; conditional complete-case risk evaluation, no future names fed to optimizer.
 errors=[];br=[];rows=[]
 for pi,ids in enumerate(probes):
  x=forward[:,ids];ok=np.isfinite(x).all(0)&(np.nan_to_num(x).std(0)>1e-7)
  if ok.sum()<min(45,len(ids)):continue
  idx=ids[ok];actual=np.var(x[:,ok].mean(1),ddof=1)*252
  if actual<=1e-12:continue
  u=risks(raw,idx);c=risks(cal,idx);v=max(u.mean(),1e-12)
  e=np.log(actual/v);logr=np.log(np.maximum(u,1e-12));errors.append(e);br.append(logr-logr.mean())
  rows.append(dict(year=year,lookback=lb,probe=pi,n=int(ok.sum()),actual=actual,raw_mean=v,cal_mean=c.mean(),raw_low=np.quantile(u,.1),raw_high=np.quantile(u,.9),cal_low=np.quantile(c,.1),cal_high=np.quantile(c,.9),raw_covered=np.quantile(u,.1)<=actual<=np.quantile(u,.9),cal_covered=np.quantile(c,.1)<=actual<=np.quantile(c,.9)))
 if len(errors)<4:return None,rows
 e=np.array(errors);b=np.array(br);rb=b-np.median(b,axis=0)
 return dict(year=year,blocks=blocks,global_error=float(np.median(e)),relative_error=float(np.sqrt(np.mean((e-np.median(e))**2))),relative_boot=float(np.sqrt(np.mean(rb**2))),n=len(e)),rows
def main():
 assert sha(ROOT/'priority/engine.cpp')=='fedf7e1f397a7cd807123de4c28e87c4fea72f84c7c8b529d2dd592a89ce533f'
 dates,names,A,R,G,F,rf,b,hashes=previous.setup(ROOT);lib=previous.library();ulib=library()
 start=dates.searchsorted('1981-01-01');dd=dates[start:];years=dd.year.to_numpy();starts=np.r_[True,dates.year[1:]!=dates.year[:-1]]
 paths={};hold=[];diag=[];probe_rows=[];cal_rows=[];exits=[];N=len(names);J=len(MODELS)
 for lb in LOOKBACKS:
  print('lookback',lb,flush=True);ctx=lib.create(N,J);p=np.zeros((len(dd),J,20));targets=np.full((J,K),-1,np.int32);buf=np.zeros((J,20));support=np.full_like(targets,-1);prev=[set() for _ in MODELS];history=[]
  for d in range(start,len(dates)):
   if starts[d]:
    date=dates[d];year=date.year;origin=dates[d-1];lo=dates.searchsorted(pd.Timestamp(year-lb,1,1));lo1=dates.searchsorted(pd.Timestamp(year-1,1,1))
    ids=np.flatnonzero(A[d]);raw=R[lo:d,ids];ok=np.isfinite(raw).all(0)&(np.nan_to_num(raw).std(0)>1e-7);ids=ids[ok].astype(np.int32);raw=R[lo:d,ids]
    Q=cov(raw);sd=np.sqrt(Q.diagonal());x1=R[lo1:d,ids];months=dates[lo1:d].to_period('M');vm=np.array([vol(x1[months==m]) for m in months.unique() if sum(months==m)>=15]);v=np.exp(np.log(np.maximum(vm,1e-7)).mean(0))
    scale=v/sd;monthly=Q*np.outer(scale,scale);n=len(ids);k=min(K,n)
    sel={'historical':select(lib,Q),'monthly_corr':select(lib,monthly)}
    # probes depend only on information at formation, including selected tail + random supports.
    rng=np.random.default_rng(1741+year*7+lb);probes=[sel['historical'],sel['monthly_corr']]+[np.sort(rng.choice(n,k,replace=False)) for _ in range(12)]
    nb,center,sigma,ny=calibrate(history);boot=bootstrap(raw,scale,12,year*193+lb)
    adapt=boot if nb==12 else bootstrap(raw,scale,nb,year*193+lb)
    # Preserve an independent sample for the unscaled adaptive probe calibration.
    sf,extra=scales(history,adapt,probes,year*211+lb);cal=adapt*sf[:,None,None]
    for prefix,stack in [('bootstrap',boot),('calibrated',cal)]:
     mean=stack.mean(0);sm=select(lib,mean);sel[prefix+'_mean']=sm
     seeds=[sm,sel['historical'],sel['monthly_corr']]
     for lam,suffix in [(.5,'sd05'),(1.,'sd1')]:
      ss=choose(ulib,stack,seeds,lam);sel[prefix+'_'+suffix]=ss
      low,obj,relax=certificate(stack,ss,lam)
      diag.append(dict(year=year,lookback=lb,model=prefix+'_'+suffix,origin=origin,eligible=n,selected=k,lambda_=lam,objective=obj,lower_bound=low,relaxation_at_iterate=relax,relative_gap=(obj-low)/obj,scenario_mean=risks(stack,ss).mean(),scenario_sd=risks(stack,ss).std(),blocks=12 if prefix=='bootstrap' else nb,cal_years=ny,scale_center=center,scale_extra=extra))
     low,obj,relax=certificate(stack,sm,0)
     diag.append(dict(year=year,lookback=lb,model=prefix+'_mean',origin=origin,eligible=n,selected=k,lambda_=0.,objective=obj,lower_bound=low,relaxation_at_iterate=relax,relative_gap=(obj-low)/obj,scenario_mean=risks(stack,sm).mean(),scenario_sd=risks(stack,sm).std(),blocks=12 if prefix=='bootstrap' else nb,cal_years=ny,scale_center=center,scale_extra=extra))
    # Certificates for ordinary discrete controls too.
    for name,q in [('historical',Q),('monthly_corr',monthly)]:
     s=sel[name];lb0,relax=lower_bound(q,k,s);obj=q[np.ix_(s,s)].mean();diag.append(dict(year=year,lookback=lb,model=name,origin=origin,eligible=n,selected=k,lambda_=0.,objective=obj,lower_bound=lb0,relaxation_at_iterate=relax,relative_gap=(obj-lb0)/obj,scenario_mean=obj,scenario_sd=0.,blocks=0,cal_years=ny,scale_center=center,scale_extra=extra))
    for j,name in enumerate(MODELS):
     s=sel[name];assert len(s)==k and len(set(s))==k;targets[j]=-1;targets[j,:k]=ids[s]
     for ii in s:hold.append(dict(model=name,lookback=lb,date=date,ticker=names[ids[ii]],weight=1/k))
    # After all decisions fixed, compute held-out probe errors only for completed years, stored for later origins.
    if year<=2025:
     end=dates.searchsorted(pd.Timestamp(year+1,1,1));forward=R[d+1:end,ids]
     rec,rows=probe_outcomes(forward,probes,adapt,cal,year,lb,nb);probe_rows.extend(rows)
     if rec is not None:history.append(rec);cal_rows.append(dict(lookback=lb,**rec))
   lib.execute(ctx,F[d],G[d],G[d-1],A[d],int(starts[d]),targets,buf,support);p[d-start]=buf
   assert np.isfinite(buf).all() and (buf[:,0]>0).all()
   for j,name in enumerate(MODELS):
    ss=set(support[j][support[j]>=0]);assert all(A[d,list(ss)]) and len(ss)==int(buf[j,19])
    if not starts[d]:
     assert ss<=prev[j]
     for x in prev[j]-ss:exits.append((name,lb,dates[d],names[x],bool(G[d,x])))
    prev[j]=ss
  lib.destroy(ctx)
  for j,name in enumerate(MODELS):paths[f'{name}__{lb}']=p[:,j].copy()
  print('completed',lb,flush=True)
 pd.DataFrame(hold).to_parquet(O/'annual_holdings.parquet',index=False);pd.DataFrame(diag).to_csv(O/'certificates.csv',index=False);pd.DataFrame(probe_rows).to_csv(O/'calibration_probes.csv',index=False);pd.DataFrame(cal_rows).to_csv(O/'calibration_years.csv',index=False);pd.DataFrame(exits,columns=['model','lookback','date','ticker','quote']).to_csv(O/'removals.csv',index=False)
 np.savez_compressed(O/'daily_paths.npz',dates=dd.to_numpy(),fields=previous.FIELDS,**paths)
 previous.O=O;previous.metrics(dd,years,rf[start:],b.iloc[start:],paths)
 (O/'audit.json').write_text(json.dumps(dict(hashes=hashes,engine=sha(ROOT/'priority/engine.cpp'),optimizer=sha(H/'optimizer.cpp'),lookbacks=LOOKBACKS,models=MODELS,scenarios=S,portfolios=len(paths),selections=len(diag),holdings=len(hold),cutoff=str(dd[-1].date()),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__)),indent=2)+'\n')
if __name__=='__main__':main()

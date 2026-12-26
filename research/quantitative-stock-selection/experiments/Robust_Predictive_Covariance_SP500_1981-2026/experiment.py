"""Predictive and robust equal-weight covariance portfolios using unchanged predecessor execution."""
from pathlib import Path
import sys,ctypes as ct,subprocess,json,hashlib,platform
import numpy as np,pandas as pd,pyarrow
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent.parent; H=Path(__file__).resolve().parent; O=H/'results'
sys.path.insert(0,str(ROOT/'priority'));import run as previous
LOOKBACKS=[2,3,5]
MODELS=['historical','vol1_corr','monthly_corr','shrink','factor','scenario_normal','scenario_high','scenario_mean','scenario_max','scenario_balanced','empirical_max']
COSTS=[0,10,25,50]
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def corr(Q):
 d=np.sqrt(np.maximum(Q.diagonal(),1e-16));return Q/np.outer(d,d)
def scale(C,v):return C*np.outer(v,v)
def corr_shrink(C):
 n=len(C);r=(C.sum()-n)/(n*(n-1));r=np.clip(r,-1/(n-1),1)
 return .75*C+.25*((1-r)*np.eye(n)+r*np.ones_like(C))
def vol(x):return np.std(x,axis=0,ddof=1)*np.sqrt(252)
def cov(x):return np.cov(x,rowvar=False)*252
def library():
 subprocess.run(['g++','-O3','-shared','-fPIC',str(H/'robust.cpp'),'-o',str(H/'robust.so')],check=True)
 lib=ct.CDLL(str(H/'robust.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 lib.robust_select.argtypes=[ct.c_int,ct.c_int,ct.c_int,dp,ip,ct.c_int,ip];lib.robust_select.restype=ct.c_double
 return lib
def select(lib,Q):
 Q=np.ascontiguousarray(Q);n=len(Q);out=np.full(50,-1,np.int32);lib.select_priority(n,Q,np.zeros(n,np.uint8),out);return out[out>=0]
def robust(lib,stack,seeds):
 n=stack.shape[1];k=min(50,n);s=np.ascontiguousarray(np.array(seeds,dtype=np.int32));out=np.full(k,-1,np.int32)
 obj=lib.robust_select(n,len(stack),k,np.ascontiguousarray(stack),s,len(s),out)
 actual=max(q[np.ix_(out,out)].mean() for q in stack);assert np.isclose(actual,obj,atol=1e-8)
 assert actual<=min(max(q[np.ix_(x,x)].mean() for q in stack) for x in seeds)+1e-8
 return out
def risk_matrices(raw,x1,market,m1,dates,market_month,elasticity):
 Q=cov(raw);C=corr(Q);v1=vol(x1);q1=cov(x1);n=len(Q)
 # Prior 12 completed calendar month geometric mean of annualized simple daily volatility.
 months=dates.to_period('M');xm=raw[-len(x1):];z=months[-len(x1):]
 vm=np.array([vol(xm[z==k]) for k in z.unique() if sum(z==k)>=15]);vmonth=np.exp(np.mean(np.log(np.maximum(vm,1e-7)),axis=0))
 # One-year beta and residual risk, longer residual correlation. Market uses same frozen EW reference inclusive of target.
 beta=((x1-x1.mean(0))*(m1-m1.mean())[:,None]).sum(0)/np.sum((m1-m1.mean())**2)
 res1=x1-m1[:,None]*beta;res=raw-market[:,None]*beta
 factor=scale(corr(cov(res)),vol(res1))+np.outer(beta,beta)*np.var(m1,ddof=1)*252
 # State thresholds based on 60 prior monthly observations only. Assign training days by their completed calendar-month realized market volatility.
 p=np.quantile(market_month.to_numpy(),[1/3,2/3]);state=np.digitize(market_month.to_numpy(),p);level=np.array([np.median(market_month.to_numpy()[state==i]) for i in range(3)])
 labels=market_month.reindex(months).to_numpy();assert np.isfinite(labels).all()
 labels=np.digitize(labels,p)
 # Same eligible universe; missing elasticities fallback to cohort median (not outcome-dependent). Constrain noisy slopes.
 ok=np.isfinite(elasticity);fallback=np.median(elasticity[ok]) if ok.any() else .5
 E=np.clip(np.where(ok,elasticity,fallback),0,1.5)
 marketvol=vol(m1);risk=[];emp=[];counts=[]
 for i in range(3):
  r=raw[labels==i];counts.append(len(r))
  if len(r)>=20:
   R=cov(r);Cs=.5*C+.5*corr(R);emp.append(.5*Q+.5*R)
  else:Cs=C;emp.append(Q)
  v=v1*(level[i]/marketvol)**E;risk.append(scale(Cs,v))
 risk=np.ascontiguousarray(risk);emp=np.ascontiguousarray(emp)
 mats=dict(historical=Q,vol1_corr=scale(C,v1),monthly_corr=scale(C,vmonth),shrink=scale(corr_shrink(C),v1),factor=factor,scenario_normal=risk[1],scenario_high=risk[2],scenario_mean=risk.mean(0))
 return mats,risk,emp,dict(low=level[0],normal=level[1],high=level[2],market1=marketvol,low_days=counts[0],normal_days=counts[1],high_days=counts[2],elastic_available=int(ok.sum()),elastic_fallback=float(fallback),median_elasticity=float(np.median(E)))
def rank_ic(x,y):
 a=rankdata(x);b=rankdata(y);a-=a.mean();b-=b.mean();return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)) if np.linalg.norm(a)*np.linalg.norm(b)>0 else np.nan
def main():
 # Prior engine and source inputs checked before modifying no historical archive.
 assert sha(ROOT/'priority/engine.cpp')=='fedf7e1f397a7cd807123de4c28e87c4fea72f84c7c8b529d2dd592a89ce533f'
 vf=ROOT/'volatility_response/results/monthly_fingerprints.parquet';assert sha(vf)=='ae95185f80ca9356a99093ad535c71f8aca0dccd7577456cc1678b747b46444e'
 V=pd.read_parquet(vf,columns=['origin','ticker','elasticity'])
 dates,names,A,R,G,F,rf,b,hashes=previous.setup(ROOT);lib=previous.library();rlib=library()
 # market monthly simple-return volatility on frozen calendar, using only completed months prior to annual origin.
 market=b.equal.to_numpy();mm=pd.Series(market,index=dates).groupby(dates.to_period('M')).std()*np.sqrt(252)
 start=dates.searchsorted('1981-01-01');dd=dates[start:];years=dd.year.to_numpy();starts=np.r_[True,dates.year[1:]!=dates.year[:-1]]
 paths={};holds=[];diag=[];pred=[];exits=[];N=len(names);K=len(MODELS)
 for lb in LOOKBACKS:
  print('lookback',lb,flush=True);ctx=lib.create(N,K);p=np.zeros((len(dd),K,20));targets=np.full((K,50),-1,np.int32);buf=np.zeros((K,20));support=np.full_like(targets,-1);prev=[set() for _ in MODELS]
  for d in range(start,len(dates)):
   if starts[d]:
    date=dates[d];origin=dates[d-1];lo=dates.searchsorted(pd.Timestamp(date.year-lb,1,1));lo1=dates.searchsorted(pd.Timestamp(date.year-1,1,1));ids=np.flatnonzero(A[d]);raw=R[lo:d,ids];ok=np.isfinite(raw).all(0)&(np.nan_to_num(raw).std(0)>1e-7);ids=ids[ok].astype(np.int32);raw=R[lo:d,ids];x1=R[lo1:d,ids]
    E=V[V.origin==origin].set_index('ticker').elasticity.reindex(names[ids]).to_numpy()
    histmm=mm.loc[:origin.to_period('M')].tail(60);assert np.isfinite(histmm).all() and np.isfinite(market[lo:d]).all()
    mats,sc,emp,dg=risk_matrices(raw,x1,market[lo:d],market[lo1:d],dates[lo:d],histmm,E)
    # Fixed scenario weights and robust direct maximum. Include single-scenario portfolios as seeds,
    # so worst-case objective can never be worse than their best maximum. Balanced scales each covariance by average stock variance.
    sels={k:select(lib,q) for k,q in mats.items()}
    seeds=[sels['historical'],sels['scenario_normal'],sels['scenario_high'],sels['scenario_mean'],select(lib,sc[0])]
    sels['scenario_max']=robust(rlib,sc,seeds)
    balanced=sc/np.mean(np.diagonal(sc,axis1=1,axis2=2),axis=1)[:,None,None]
    sels['scenario_balanced']=robust(rlib,balanced,seeds)
    es=[sels['historical']]+[select(lib,q) for q in emp]+[select(lib,emp.mean(0))]
    sels['empirical_max']=robust(rlib,emp,es)
    # Diagnostic matrix prediction on fixed forward-observed cohort; realized full year, not available to optimizer.
    end=dates.searchsorted(pd.Timestamp(date.year+1,1,1));forward=R[d+1:end,ids];fwdok=np.isfinite(forward).all(0)&(np.nan_to_num(forward).std(0)>1e-7)
    idx=np.flatnonzero(fwdok)
    if date.year<=2025 and len(idx)>=20:
     actual=cov(forward[:,idx]);tr=np.triu_indices(len(idx),1)
     evalm={**mats}
     # Mean scenario risk is a prediction; worst-case matrices are scenario objectives, not forecasts.
     evalm['empirical_mean']=emp.mean(0)
     for k,Q in evalm.items():
      q=Q[np.ix_(idx,idx)];x=q[tr];y=actual[tr]
      pred.append(dict(year=date.year,lookback=lb,model=k,n=len(idx),pairs=len(x),cov_ic=rank_ic(x,y),cov_mae=np.mean(abs(x-y)),vol_ic=rank_ic(np.sqrt(q.diagonal()),np.sqrt(actual.diagonal())),vol_mae=np.mean(abs(np.sqrt(q.diagonal())-np.sqrt(actual.diagonal())))))
    for j,k in enumerate(MODELS):
     loc=sels[k];assert len(loc)==min(50,len(ids)) and len(set(loc))==len(loc)
     targets[j]=-1;targets[j,:len(loc)]=ids[loc]
     vv=[q[np.ix_(loc,loc)].mean() for q in sc];bv=[q[np.ix_(loc,loc)].mean() for q in balanced];ev=[q[np.ix_(loc,loc)].mean() for q in emp]
     qq=mats.get(k,mats['scenario_mean']);q=qq[np.ix_(loc,loc)]
     diag.append(dict(model=k,lookback=lb,date=date,origin=origin,roster=int(A[d].sum()),eligible=len(ids),selected=len(loc),estimated_vol=np.sqrt(q.mean()),scenario_low=np.sqrt(vv[0]),scenario_normal=np.sqrt(vv[1]),scenario_high=np.sqrt(vv[2]),scenario_worst=np.sqrt(max(vv)),normalized_worst=max(bv),empirical_worst=np.sqrt(max(ev)),**dg))
     for i in loc:holds.append(dict(model=k,lookback=lb,date=date,ticker=names[ids[i]],weight=1/len(loc)))
   lib.execute(ctx,F[d],G[d],G[d-1],A[d],int(starts[d]),targets,buf,support);p[d-start]=buf
   assert np.isfinite(buf).all() and (buf[:,0]>0).all()
   for j,k in enumerate(MODELS):
    S=set(support[j][support[j]>=0]);assert all(A[d,list(S)]) and len(S)==int(buf[j,19])
    if not starts[d]:
     assert S<=prev[j]
     for x in prev[j]-S:exits.append((k,lb,dates[d],names[x],bool(G[d,x])))
    prev[j]=S
  lib.destroy(ctx)
  for j,k in enumerate(MODELS):paths[f'{k}__{lb}']=p[:,j].copy()
  print('completed',lb,flush=True)
 pd.DataFrame(holds).to_parquet(O/'annual_holdings.parquet',index=False);pd.DataFrame(diag).to_csv(O/'risk_diagnostics.csv',index=False);pd.DataFrame(pred).to_csv(O/'matrix_predictions.csv',index=False);pd.DataFrame(exits,columns=['model','lookback','date','ticker','quote']).to_csv(O/'removals.csv',index=False)
 np.savez_compressed(O/'daily_paths.npz',dates=dd.to_numpy(),fields=previous.FIELDS,**paths)
 previous.O=O;previous.metrics(dd,years,rf[start:],b.iloc[start:],paths)
 (O/'audit.json').write_text(json.dumps(dict(hashes=hashes,vri_sha256=sha(vf),engine_sha256=sha(ROOT/'priority/engine.cpp'),robust_sha256=sha(H/'robust.cpp'),lookbacks=LOOKBACKS,models=MODELS,costs=COSTS,portfolios=len(paths),selections=len(diag),holdings=len(holds),cutoff=str(dd[-1].date()),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__)),indent=2)+'\n')
if __name__=='__main__':main()

"""Fixed/variable equal-weight cardinality and long-only continuous risk optimization."""
from pathlib import Path
import sys,ctypes as ct,subprocess,json,hashlib,platform
import numpy as np,pandas as pd,pyarrow
H=Path(__file__).resolve().parent;O=H/'results';ROOT=H.parent
sys.path.insert(0,str(ROOT/'priority'));import run as previous
COUNTS=[5,10,20,30,50,75,100,150,200,300,100000]
MODELS=[f'ew{k}' for k in COUNTS[:-1]]+['ew_all','ew_variable','gmv','gmv_cap2']
LOOKBACKS=[2,3,5]
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def lib():
 subprocess.run(['g++','-O3','-shared','-fPIC',str(H/'engine.cpp'),'-o',str(H/'engine.so')],check=True)
 l=ct.CDLL(str(H/'engine.so'));d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 l.select_sizes.argtypes=[ct.c_int,d,ct.c_int,i,i,i,d];l.solve_weighted.argtypes=[ct.c_int,d,ct.c_double,d,d];l.solve_weighted.restype=ct.c_int
 l.create_size.argtypes=[ct.c_int,ct.c_int];l.create_size.restype=ct.c_void_p;l.destroy_size.argtypes=[ct.c_void_p]
 l.execute_size.argtypes=[ct.c_void_p,d,b,b,b,ct.c_int,i,d,b,d];return l
def select(l,Q,counts=COUNTS):
 n=len(Q);c=np.array(counts,np.int32);out=np.full((len(c),n),-1,np.int32);v=np.full(n,-1,np.int32);curve=np.empty(n)
 l.select_sizes(n,np.ascontiguousarray(Q),len(c),c,out,v,curve)
 return [x[x>=0] for x in out]+[v[v>=0]],curve
def weighted(l,Q,initial,cap):
 w=initial.copy();cert=np.empty(2);it=l.solve_weighted(len(Q),np.ascontiguousarray(Q),cap,w,cert)
 assert abs(w.sum()-1)<1e-9 and w.min()>=-1e-10 and w.max()<=cap+1e-9
 assert np.isclose(w@Q@w,cert[1],atol=1e-9) and cert[0]<=cert[1]+1e-9
 # remove numerical zero positions only; renormalize
 w[w<1e-13]=0;w/=w.sum();return w,cert,it
def main():
 dates,names,A,R,G,F,rf,b,hashes=previous.setup(ROOT);l=lib();old=previous.library()
 assert sha(ROOT/'priority/engine.cpp')=='fedf7e1f397a7cd807123de4c28e87c4fea72f84c7c8b529d2dd592a89ce533f'
 start=dates.searchsorted('1981-01-01');dd=dates[start:];years=dd.year.to_numpy();starts=np.r_[True,dates.year[1:]!=dates.year[:-1]]
 paths={};hold=[];diag=[];curves=[];N=len(names);J=len(MODELS);eq=np.array([1]*(J-2)+[0,0],np.uint8)
 for lb in LOOKBACKS:
  print('lookback',lb,flush=True);ctx=l.create_size(N,J);p=np.zeros((len(dd),J,20));targets=np.full((J,N),-1,np.int32);weights=np.zeros((J,N));buf=np.zeros((J,20))
  for d in range(start,len(dates)):
   if starts[d]:
    date=dates[d];year=date.year;lo=dates.searchsorted(pd.Timestamp(year-lb,1,1));ids=np.flatnonzero(A[d]);raw=R[lo:d,ids];ok=np.isfinite(raw).all(0)&(np.nan_to_num(raw).std(0)>1e-7);ids=ids[ok].astype(np.int32);raw=R[lo:d,ids];Q=np.ascontiguousarray(np.cov(raw,rowvar=False)*252);n=len(ids)
    sels,curve=select(l,Q);wlist=[];caps=[];certlist=[];itlist=[]
    # 50-stock selection exact equality with predecessor on same candidate pool.
    oldout=np.full(50,-1,np.int32);old.select_priority(n,Q,np.zeros(n,np.uint8),oldout)
    assert np.array_equal(sels[4],oldout[oldout>=0]),(lb,year)
    for s in sels:
     w=np.full(len(s),1/len(s));wlist.append(w);caps.append(np.nan);certlist.append((np.nan,np.nan));itlist.append(0)
    init=np.zeros(n);init[sels[4]]=1/len(sels[4])
    wc,cc,ic=weighted(l,Q,init,max(.02,1/n))
    # Start unconstrained from the better feasible solution (capped GMV or variable EW).
    iv=np.zeros(n);iv[sels[-1]]=1/len(sels[-1]);i0=iv if iv@Q@iv<wc@Q@wc else wc
    wu,cu,iu=weighted(l,Q,i0,1.)
    assert cu[1]<=min(iv@Q@iv,cc[1])+1e-9 and cc[1]<=init@Q@init+1e-9
    for w,c,it,cap in [(wu,cu,iu,1.),(wc,cc,ic,max(.02,1/n))]:
     s=np.flatnonzero(w>0).astype(np.int32);sels.append(s);wlist.append(w[s]);caps.append(cap);certlist.append(c);itlist.append(it)
    fixed=[]
    for j,(m,s,w) in enumerate(zip(MODELS,sels,wlist)):
     assert len(s)==len(set(s)) and np.isclose(w.sum(),1)
     var=w@Q[np.ix_(s,s)]@w;low=cu[0] if j<J-2 else certlist[j][0];gap=(var-low)/var
     if j<len(COUNTS):fixed.append(var)
     if m=='ew_variable':assert var<=min(fixed)+1e-9
     targets[j]=-1;targets[j,:len(s)]=ids[s];weights[j]=0;weights[j,:len(s)]=w
     diag.append(dict(year=year,date=date,origin=dates[d-1],lookback=lb,model=m,eligible=n,selected=len(s),effective_n=1/(w@w),max_weight=w.max(),predicted_vol=np.sqrt(var),variance=var,lower_bound=low,gap=gap,cap=caps[j],iterations=itlist[j]))
     for x,ww in zip(s,w):hold.append(dict(year=year,date=date,lookback=lb,model=m,ticker=names[ids[x]],weight=ww))
    curves.extend(dict(year=year,lookback=lb,k=k+1,greedy_variance=v) for k,v in enumerate(curve))
   l.execute_size(ctx,F[d],G[d],G[d-1],A[d],int(starts[d]),targets,weights,eq,buf);p[d-start]=buf
   assert np.isfinite(buf).all() and (buf[:,0]>0).all()
  l.destroy_size(ctx)
  for j,m in enumerate(MODELS):paths[f'{m}__{lb}']=p[:,j].copy()
  print('completed',lb,flush=True)
 pd.DataFrame(hold).to_parquet(O/'annual_holdings.parquet',index=False);pd.DataFrame(diag).to_csv(O/'selection_diagnostics.csv',index=False);pd.DataFrame(curves).to_parquet(O/'greedy_curve.parquet',index=False)
 np.savez_compressed(O/'daily_paths.npz',dates=dd.to_numpy(),fields=previous.FIELDS,**paths);previous.O=O;previous.metrics(dd,years,rf[start:],b.iloc[start:],paths)
 (O/'audit.json').write_text(json.dumps(dict(hashes=hashes,engine=sha(H/'engine.cpp'),predecessor=sha(ROOT/'priority/engine.cpp'),lookbacks=LOOKBACKS,models=MODELS,paths=len(paths),selections=len(diag),holdings=len(hold),cutoff=str(dd[-1].date()),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__),indent=2)+'\n')
if __name__=='__main__':main()

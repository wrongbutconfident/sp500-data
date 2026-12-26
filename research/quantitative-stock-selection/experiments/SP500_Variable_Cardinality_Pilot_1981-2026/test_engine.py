import ctypes as ct,pathlib,itertools
import numpy as np
lib=ct.CDLL(str(pathlib.Path(__file__).resolve().parent/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.step.argtypes=[ct.c_void_p,ct.c_int,dp,ip,bp,dp,bp,bp,bp,ct.c_int,ip,dp,ip,ip,ip,dp,ip];lib.step.restype=None
def init(Q):
 n=len(Q);ids=np.arange(n,dtype=np.int32);a=np.ones(n,np.uint8);f=np.ones(n);freq=np.array([4],np.int32);th=np.array([.0025]);p=np.array([3],np.int32);ctl=np.array([0],np.int32);t=np.array([0],np.int32);out=np.empty((1,22));support=np.empty((1,58),np.int32);ctx=lib.create(n,1)
 def step(Q):
  lib.step(ctx,n,np.ascontiguousarray(Q),ids,a,f,a,a,a,4,freq,th,p,ctl,t,out,support);return support[0,support[0]>=0].copy(),out.copy()
 return ctx,step
def v(Q,s):return Q[np.ix_(s,s)].mean()
def main():
 Q=np.eye(8);ctx,step=init(Q);s,_=step(Q);assert set(s)==set(range(8))
 Q[-1,-1]=100.
 for j in range(3):
  s,o=step(Q);assert (7 not in s)==(j==2)
 assert len(s)==7 and o[0,21]==1
 Q[-1,-1]=1.
 for j in range(3):
  s,o=step(Q);assert (7 in s)==(j==2)
 assert len(s)==8 and o[0,20]==1;lib.destroy(ctx)
 rng=np.random.default_rng(7);hits=0
 for k in range(40):
  x=rng.normal(size=(8,8));Q=x@x.T;ctx,step=init(Q);s,_=step(Q);lib.destroy(ctx)
  best=min(v(Q,np.array(c)) for m in range(1,9) for c in itertools.combinations(range(8),m));hits+=int(np.isclose(v(Q,s),best,atol=1e-10))
  outside=set(range(8))-set(s)
  neighbors=[list(s)+[j] for j in outside]+[list(set(s)-{j}) for j in s if len(s)>1]+[list((set(s)-{i})|{j}) for i in s for j in outside]
  assert all(v(Q,s)<=v(Q,n)+1e-10 for n in neighbors)
 print('add/drop + persistence tests passed; local optimum 40/40; exhaustive global match',hits,'/40 (diagnostic, not proof)')
if __name__=='__main__':main()

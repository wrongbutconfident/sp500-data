import ctypes as ct,pathlib,numpy as np
from run import Window
def test_cov():
 rng=np.random.default_rng(19);r=rng.normal(0,.02,(300,6));r[33,2]=np.nan;r[150,4]=np.nan
 v=np.isfinite(r);x=np.where(v,r,0);w=Window(x,v,0,100)
 for d in range(100,300):
  w.advance(d-100,d);C,ok=w.cov();y=r[d-100:d];valid=np.isfinite(y).all(axis=0)
  assert np.array_equal(valid,ok)
  np.testing.assert_allclose(C[np.ix_(ok,ok)],np.cov(y[:,ok],rowvar=False)*252,atol=1e-12)
def test_swaps():
 lib=ct.CDLL(str(pathlib.Path(__file__).resolve().parent/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.step.argtypes=[ct.c_void_p,ct.c_int,dp,ip,bp,dp,bp,bp,bp,ct.c_int,ip,dp,ip,ip,dp,ip];lib.step.restype=None
 N=51;K=3;ctx=lib.create(N,K);ids=np.arange(N,dtype=np.int32);a=np.ones(N,np.uint8);f=np.ones(N);freq=np.ones(K,np.int32);th=np.array([0.,0.,.05]);p=np.array([1,3,1],np.int32);ctl=np.zeros(K,np.int32);out=np.empty((K,20));support=np.empty((K,50),np.int32)
 Q=np.eye(N);Q[-1,-1]=2
 lib.step(ctx,N,Q,ids,a,f,a,a,a,1,freq,th,p,ctl,out,support);assert not (support==50).any()
 Q[-1,-1]=.01
 for d in range(1,4):
  lib.step(ctx,N,Q,ids,a,f,a,a,a,1,freq,th,p,ctl,out,support)
  assert 50 in support[0] and (50 in support[1])==(d==3) and 50 not in support[2]
  if d==1:assert out[0,12]==1 and np.isclose(out[0,17],.99/50) and out[1,15]==1
 lib.destroy(ctx)
 print('threshold and three-assessment persistence, rolling covariance tests passed')
if __name__=='__main__':test_cov();test_swaps()

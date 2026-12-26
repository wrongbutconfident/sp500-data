import ctypes as ct,pathlib,numpy as np
lib=ct.CDLL(str(pathlib.Path(__file__).resolve().parent/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.dual_step.argtypes=[ct.c_void_p,ct.c_int,dp,bp,dp,bp,bp,bp,dp,dp,ip,dp,ip,dp];lib.dual_step.restype=None
def main():
 N=2;K=2;ctx=lib.create(N,K);a=np.ones(N,np.uint8);f=np.ones(N);t=np.array([.005,.005]);w=np.array([0,1],np.int32);out=np.empty((K,22));s=np.empty((K,58),np.int32);actual=np.empty((K,N))
 def step(Q):
  lib.dual_step(ctx,N,np.ascontiguousarray(Q),a,f,a,a,a,t,t,w,out,s,actual)
 step(np.eye(N));np.testing.assert_allclose(actual,[[.5,.5],[.5,.5]])
 step(np.diag([1.,9.]))
 assert out[0,6]==1 and out[0,19]==1 and out[1,15]==1 and out[1,6]==0
 np.testing.assert_allclose(actual,[[1,0],[.9,.1]],atol=1e-6)
 step(np.diag([1.,9.]));assert (out[:,7]==0).all()
 lib.destroy(ctx)
 print('analytic equal-support selection and weighted risk-reset tests passed')
if __name__=='__main__':main()

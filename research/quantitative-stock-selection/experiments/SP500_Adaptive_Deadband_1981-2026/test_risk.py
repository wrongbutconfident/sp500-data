import numpy as np
from experiment import risk_matrices
def test_rolling():
 rng=np.random.default_rng(127);r=rng.normal(0,.01,(840,50));r[170,6]=np.nan;r[780,3]=np.nan
 monthly=np.array([760,800]);months=np.array([1,2]);si=np.tile(np.arange(50),(2,1));out=risk_matrices(r,monthly,months,si,1,760)
 for d in [760,761,779,780,781,799,800,820,839]:
  x=r[d-756:d];valid=np.isfinite(x).all(axis=1);x=x[valid];ages=np.arange(755,-1,-1)[valid];vs=[]
  for hl in [63,126,252]:
   w=np.exp2(-ages/hl);w/=w.sum();y=x-w@x;vs.append((y.T*w)@y/(1-w@w)*252)
  for j in range(2):
   scale=np.sqrt(np.diag(vs[0])/np.diag(vs[j+1]));expected=vs[j+1]*np.outer(scale,scale);np.testing.assert_allclose(out[j][d-760],expected,rtol=1e-6,atol=1e-8)
 print('Independent direct EW covariance check passed (including missing observations and rolling-window boundary).')
if __name__=='__main__':test_rolling()

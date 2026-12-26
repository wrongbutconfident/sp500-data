import unittest
from experiment import *
class Tests(unittest.TestCase):
 def test_elasticity(self):
  rng=np.random.default_rng(3);x=rng.normal(size=60);y=np.c_[.8+1.5*x,-.2+.3*x];f=fit_fingerprint(y,x,36)
  np.testing.assert_allclose(f['elasticity'],[1.5,.3],atol=1e-8)
  np.testing.assert_allclose(f['change_elasticity'],[1.5,.3],atol=1e-8)
 def test_asymmetric(self):
  rng=np.random.default_rng(4);x=np.cumsum(rng.normal(size=80));dx=np.diff(x);y=np.r_[0,np.cumsum(2*np.maximum(dx,0)+.4*np.minimum(dx,0))][:,None];f=fit_fingerprint(y,x,36)
  np.testing.assert_allclose(f['rising_change'],[2],atol=1e-8);np.testing.assert_allclose(f['falling_change'],[.4],atol=1e-8)
 def test_missing(self):
  x=np.arange(60.);y=x[:,None];y[:30]=np.nan;self.assertTrue(np.isnan(fit_fingerprint(y,x,36)['elasticity'][0]))
 def test_beta_decomposition(self):
  rng=np.random.default_rng(8);m=rng.normal(size=(252,1))*.01;x=2*m+rng.normal(size=(252,1))*.005
  v,mv,b,c,cv,r=moments(x,m,227);np.testing.assert_allclose(v**2,r**2+(b*mv)**2)
 def test_causal_prefix(self):
  rng=np.random.default_rng(2);x=rng.normal(size=72);y=rng.normal(size=(72,2));f=fit_fingerprint(y[:60],x[:60],36);x[60:]=999;y[60:]=-999;g=fit_fingerprint(y[:60],x[:60],36)
  for k in f:np.testing.assert_allclose(f[k],g[k],equal_nan=True)
 def test_rank(self):
  self.assertAlmostEqual(ic(np.arange(20.),np.arange(20.)),1)
if __name__=='__main__':unittest.main(verbosity=2)

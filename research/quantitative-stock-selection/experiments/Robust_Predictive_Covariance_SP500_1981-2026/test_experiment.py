import unittest,itertools
from experiment import *
class Tests(unittest.TestCase):
 def test_minmax(self):
  # Two states with conflicting favorite assets; robust pair must reduce worst-case risk.
  q=np.ascontiguousarray(np.array([np.diag([.01,.01,.08,.08]),np.diag([.08,.08,.01,.01])]))
  lib=library(); seeds=np.array([[0,1],[2,3]],dtype=np.int32);out=np.full(2,-1,np.int32)
  r=lib.robust_select(4,2,2,q,seeds,2,out)
  actual=max(s[np.ix_(out,out)].mean() for s in q)
  exact=min(max(s[np.ix_(x,x)].mean() for s in q) for x in itertools.combinations(range(4),2))
  self.assertAlmostEqual(r,actual);self.assertAlmostEqual(actual,exact);self.assertLess(actual,.04)
 def test_corr_shrink_psd(self):
  rng=np.random.default_rng(1);x=rng.normal(size=(40,20));C=corr(cov(x));Q=corr_shrink(C);self.assertTrue(np.linalg.eigvalsh(Q).min()>-1e-9);np.testing.assert_allclose(Q.diagonal(),1)
 def test_scale(self):
  c=np.array([[1.,.3],[.3,1.]]);q=scale(c,np.array([.2,.4]));np.testing.assert_allclose(q,[[.04,.024],[.024,.16]])
 def test_scenarios_psd(self):
  rng=np.random.default_rng(2);dates=pd.bdate_range('2000-01-01','2001-12-31');m=rng.normal(0,.01,len(dates));x=m[:,None]+rng.normal(0,.02,(len(dates),8));cut=np.sum(dates.year==2000)
  mm=pd.Series(rng.uniform(.1,.3,24),index=pd.period_range('2000-01','2001-12',freq='M'))
  mats,sc,emp,d=risk_matrices(x,x[cut:],m,m[cut:],dates,mm,np.array([np.nan,.2,.3,.5,.6,.8,1,1.2]))
  for q in [*mats.values(),*sc,*emp]:self.assertGreater(np.linalg.eigvalsh(q).min(),-1e-8)
  self.assertEqual(d['elastic_available'],7);self.assertEqual(sum(d[k] for k in ['low_days','normal_days','high_days']),len(dates))
if __name__=='__main__':unittest.main(verbosity=2)

import unittest
from experiment import *
class Test(unittest.TestCase):
 def test_identity(self):
  p=np.linspace(-.01,.012,21)[:,None];x=p*2
  a=stats(x,p,min_n=21);self.assertAlmostEqual(a['beta'][0],2);self.assertAlmostEqual(a['corr'][0],1);self.assertAlmostEqual(a['cov'][0],2*np.var(p,ddof=1)*252)
 def test_peer(self):
  x=np.array([[1.,2.,3.],[3.,4.,5.]])
  np.testing.assert_allclose(peers(x,np.array([True,True,True])),[[2.5,2,1.5],[4.5,4,3.5]])
 def test_censor(self):
  x=np.repeat(-.01,21)[:,None];y=x.copy();z=response(x,y,-1,np.repeat(.001,21)[:,None]);self.assertEqual(z['recovery_days'][0],22);self.assertEqual(z['recovered'][0],0)
  z=response(x,y,-1,np.repeat(.1,21)[:,None]);self.assertEqual(z['recovery_days'][0],3)
  self.assertTrue(np.isnan(response(x,y,-1)['post_return'][0]))
 def test_embargo(self):
  d=pd.Timestamp('2000-01-01');old=[(d-pd.Timedelta(days=20),1.),(d-pd.Timedelta(days=1),3.),(d,100.),(d+pd.Timedelta(days=1),100.)]
  a,n,last=hist_before(old,d,d-pd.Timedelta(days=30),'beta');self.assertEqual(a,2);self.assertEqual(n,2);self.assertLess(last,d)
 def test_no_future_in_event(self):
  x=np.linspace(-.02,.01,21)[:,None];p=x/2
  a=response(x,p,-1,np.ones_like(x)*.1);b=response(x,p,-1,np.ones_like(x)*-.1)
  for k in ['beta','corr','cov','exposure','lag_beta','drawdown','peak_time']:np.testing.assert_allclose(a[k],b[k])
if __name__=='__main__':unittest.main(verbosity=2)

import unittest
import numpy as np,pandas as pd
from experiment import trigger_windows,avg_corr,fit,prior_roster,scores_for_event
from summarize import holm
class Tests(unittest.TestCase):
 def test_coordinated_sign_and_prefix(self):
  rng=np.random.default_rng(31);x=rng.normal(0,.001,(50,30));x[:5]+=np.linspace(.01,.03,5)[:,None];x[10:15]-=np.linspace(.01,.03,5)[:,None]
  full=list(trigger_windows(x,np.full(30,.002),5))
  self.assertEqual(full[0][:3],(0,4,1));self.assertTrue(any(v[2]==-1 for v in full))
  for t in [5,10,15,30]:
   prefix=list(trigger_windows(x[:t],np.full(30,.002),5))
   self.assertEqual([v[:6] for v in prefix],[v[:6] for v in full if v[1]<t])
  self.assertTrue(all(a[1]<b[0] for a,b in zip(full,full[1:])))
 def test_independent_no_event(self):
  x=np.tile(np.r_[[.01]*15,[-.01]*15],(5,1))
  self.assertFalse(list(trigger_windows(x,np.full(30,.01),5)))
 def test_corr(self):
  x=np.random.default_rng(2).normal(size=(21,40));c=np.corrcoef(x.T);self.assertAlmostEqual(avg_corr(x),(c.sum()-40)/(40*39))
 def test_loo_regression(self):
  x=np.random.default_rng(1).normal(size=(252,30));b,a,c,_,_=fit(x);peer=x[:,1:].mean(1);self.assertAlmostEqual(b[0],np.cov(x[:,0],peer)[0,1]/np.var(peer,ddof=1))
 def test_roster(self):
  m=pd.DataFrame(dict(ticker=['A','B'],start=pd.to_datetime(['2000-01-01','2001-01-01']),end=pd.to_datetime(['2001-01-01',None])))
  self.assertEqual(prior_roster(m,pd.Timestamp('2001-01-01')),{'B'})
 def test_holm(self):
  np.testing.assert_allclose(holm(np.array([.01,.03,.2,.02])),[.04,.06,.2,.06])
 def test_history_excludes_overlap(self):
  rows=[]
  for i,(s,e) in enumerate([('2020-01-01','2020-01-05'),('2020-01-06','2020-01-10'),('2020-01-11','2020-01-15'),('2020-01-14','2020-01-18'),('2020-01-19','2020-01-23')]):
   for j in range(10):
    rows.append(dict(event_id=i,scope='market',group='market',window=5,direction=-1,start=pd.Timestamp(s),end=pd.Timestamp(e),ticker=str(j),resistance=float(j),residual_resistance=float(j),beta=float(j),conditional_beta=float(j),correlation=float(j),volatility=float(j),stock_log_return=float(j),loo_breadth_mag_pass=True))
  g=list(scores_for_event(pd.DataFrame(rows)))
  self.assertEqual(g[3][0].history_n.iloc[0],2);self.assertEqual(g[4][0].history_n.iloc[0],4)
if __name__=='__main__':unittest.main()

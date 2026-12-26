import unittest,numpy as np
from run import library
from pathlib import Path
class TestOptimizer(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.lib=library()
 def select(self,q,p):
  out=np.full(50,-1,np.int32);self.lib.select_priority(len(q),np.ascontiguousarray(q,dtype=float),np.ascontiguousarray(p,dtype=np.uint8),out);return out[out>=0]
 def test_locked_priority_and_backfill(self):
  q=np.diag(np.linspace(1,2,60));p=np.zeros(60,np.uint8);p[55:]=1
  s=self.select(q,p);self.assertEqual(len(s),50);self.assertTrue(set(range(55,60))<=set(s));self.assertEqual(set(s),set(range(45))|set(range(55,60)))
 def test_priority_only(self):
  q=np.diag(np.linspace(1,2,75));p=np.zeros(75,np.uint8);p[20:]=1
  self.assertEqual(set(self.select(q,p)),set(range(20,70)))
 def test_no_priority(self):
  q=np.diag(np.linspace(1,2,60));p=np.zeros(60,np.uint8)
  self.assertEqual(set(self.select(q,p)),set(range(50)))
 def test_insufficient(self):
  q=np.eye(15);p=np.zeros(15,np.uint8);p[-4:]=1
  self.assertEqual(set(self.select(q,p)),set(range(15)))
 def test_covariance_offdiag(self):
  # Lowest individual volatility does not necessarily minimize joint variance.
  n=51;q=np.eye(n);q[0,0]=.2;q[0,1:50]=.06;q[1:50,0]=.06
  # PSD, last stock rank 50 ties individually but reduces joint covariance.
  self.assertGreaterEqual(np.linalg.eigvalsh(q).min(),-1e-10)
  self.assertNotIn(0,self.select(q,np.zeros(n,np.uint8)))
if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from regime import scan, online, retrospective
from run import load, cluster
from explore import segmented
import pandas as pd
class Tests(unittest.TestCase):
    def test_step(self):
        x=np.r_[np.zeros(30),np.ones(30)]
        self.assertEqual(scan(x,8)[1],30)
        self.assertEqual(retrospective(x,8,12),[30])
        e,_,_=online(x,8,12)
        self.assertLessEqual(abs(e[0]['boundary']-30),8)
        self.assertGreaterEqual(e[0]['alarm'],30)
        self.assertGreaterEqual(e[0]['alarm']-e[0]['boundary']+1,8)
    def test_prefix(self):
        x=np.random.default_rng(123).normal(size=200);x[90:]+=1.5
        e,a,b=online(x,8,12)
        for n in [16,50,100,150,199]:
            f,c,d=online(x[:n],8,12)
            self.assertEqual(f,[v for v in e if v['alarm']<n])
            np.testing.assert_array_equal(c,a[:n]);np.testing.assert_array_equal(d,b[:n])
    def test_constant(self):
        x=np.ones(60)
        self.assertFalse(online(x,8,12)[0]);self.assertFalse(retrospective(x,8,12))
    def test_publication(self):
        _,m,a=load();valid=m.filing_date.notna()
        self.assertTrue((m.loc[valid,'filing_date']<m.loc[valid,'trading_date']).all())
        self.assertEqual(len(a),32)
        np.testing.assert_allclose(m.loc[valid,'close'],m.loc[valid,'eps']*m.loc[valid,'pe'])
        self.assertTrue(m.loc[~valid,'eps'].isna().all())
    def test_clustering_counts_event(self):
        _,m,_=load();m["market_relative_tr"]=m.adj_close/m.market_cap_index
        c,_=cluster(m,[dict(series="adj_close",method="online",alarm="2022-10-31",boundary="2022-01-31")])
        row=c[(c.benchmark=="cap") & (c.threshold==.1) & (c.series=="adj_close") & (c.method=="online")].iloc[0]
        self.assertEqual(row.event_count,1);self.assertEqual(row.hits,1)
    def test_segmented(self):
        y=pd.Series(np.r_[np.arange(20),100-np.arange(20)])
        fit=segmented(y,k=2,min_size=5)
        self.assertEqual([(i,j) for i,j,_ in fit],[(0,20),(20,40)])
if __name__=='__main__':unittest.main()

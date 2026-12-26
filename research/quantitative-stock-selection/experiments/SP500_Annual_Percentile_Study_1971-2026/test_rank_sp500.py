import unittest
import pandas as pd
from rank_sp500 import rank, summarize, base
class TestRank(unittest.TestCase):
    def test_ties_and_years(self):
        d=pd.DataFrame({'year':[2000]*4+[2001]*2,'annual_return':[.2,.2,.1,-.1,1.,0.]})
        x=rank(d)
        self.assertEqual(list(x['rank']),[1.5,1.5,3,4,1,2])
        self.assertAlmostEqual(x.percentile.iloc[0],100*2.5/3)
        self.assertTrue((x.groupby('year').percentile.mean().round(10)==50).all())
    def test_historical_suffix(self):
        self.assertEqual(base('ABC-199812'),'ABC')
        self.assertEqual(base('BRK.B'),'BRK-B')
if __name__=='__main__':unittest.main()

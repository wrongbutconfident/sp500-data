import unittest
import pandas as pd
import numpy as np
from pathlib import Path
from backtest import read_inputs,scores,metrics
class TestBacktest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.m,cls.h,cls.b=read_inputs(Path('input'))
    def test_future_rows_do_not_change_scores(self):
        y=1995; roster=self.d.loc[self.d.year==y,'ticker']
        a=scores(self.h,roster,y,20)
        changed=self.h.copy(); changed.loc[changed.year>=y,'above']=True
        changed.loc[changed.year>=y,'percentile']=100.
        pd.testing.assert_frame_equal(a,scores(changed,roster,y,20))
        self.assertTrue((a.last_observation<y).all())
        self.assertTrue((a.first_observation>=1975).all())
        self.assertTrue((a.observations>=10).all())
        self.assertTrue(a.ticker.isin(roster).all())
    def test_min_history_and_rolling_windows(self):
        for y in [1995,2001,2026]:
            roster=self.d.loc[self.d.year==y,'ticker']
            for w in [None,10,20,30]:
                s=scores(self.h,roster,y,w)
                self.assertGreaterEqual(len(s),50)
                self.assertTrue((s.last_observation<y).all())
                if w:self.assertTrue((s.first_observation>=max(1971,y-w)).all())
                self.assertTrue((s.wins<=s.observations).all())
                self.assertTrue(s.frequency.is_monotonic_decreasing)
    def test_ties_and_metrics(self):
        v=pd.Series([2.,1.,1.,0.])
        pct=100*(4-v.rank(ascending=False,method='average'))/3
        self.assertEqual(list(pct),[100.,50.,50.,0.])
        a=metrics([.1,-.2,.25],[0,.1,.1])
        self.assertAlmostEqual(a['terminal_wealth_10000'],11000)
        self.assertAlmostEqual(a['annual_end_max_drawdown'],-.2)
if __name__=='__main__':unittest.main()

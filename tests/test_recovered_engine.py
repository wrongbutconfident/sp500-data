"""Offline synthetic regression checks for the recovered backtester delta.

No market dataset downloads, credentials, network calls or historical-return claims.
"""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from qbt import Strategy
from qbt.data import Market
from qbt import engine


def fixture(membership=None, tradability=None):
    dates = pd.bdate_range("1999-01-04", periods=7)
    member = np.array(membership if membership is not None else [[True, True]] * len(dates), dtype=bool)
    tradable = np.array(tradability if tradability is not None else [[True, True]] * len(dates), dtype=bool)
    m = Market(dates=dates, tickers=["AAA", "BBB"], member=member, tradable=tradable,
               exit_gaps=pd.DataFrame({"ticker": [], "change": []}))
    for f in ("adj_close", "open", "close"):
        m._panels[f] = np.full((len(dates), 2), 10.0)
    return m


class BuyOnce(Strategy):
    name = "Offline synthetic exit regression"
    start = "1999-01-04"
    end = "1999-01-12"
    cash = 10000
    universe = "sp500"
    benchmark = None
    schedule = "annual"
    schedule_when = "start"
    entry_lag = 1
    cost_bps = 0
    slippage_bps = 0
    sell_if_not_member = True
    min_trade_value = 0
    min_trade_bps = 0
    def on_rebalance(self, ctx):
        ctx.equal_weight(["AAA", "BBB"])


class TinyTrade(BuyOnce):
    def on_rebalance(self, ctx):
        ctx.set_weights({"AAA": 0.0001})


class RecoveryTests(unittest.TestCase):
    def run_with_market(self, strategy, m):
        with patch.object(engine, "_MARKET", m):
            return strategy().run(verbose=False)

    def test_daily_member_exit_one_trading_day_after_removal(self):
        m = fixture(membership=[[True, True], [True, True], [True, False],
                                [True, False], [True, False], [True, False], [True, False]])
        r = self.run_with_market(BuyOnce, m)
        tr = r.trades
        self.assertEqual(list(tr.side), ["BUY", "BUY", "SELL"])
        sell = tr.iloc[-1]
        self.assertEqual(sell.ticker, "BBB")
        self.assertEqual(sell.date, m.dates[3])
        self.assertEqual(sell.weight_after, 0)
        self.assertNotIn("BBB", r.strategy.portfolio.positions)
        self.assertIn("AAA", r.strategy.portfolio.positions)

    def test_no_rebalance_on_non_signal_day(self):
        r = self.run_with_market(BuyOnce, fixture())
        self.assertEqual(len(r.trades), 2)
        self.assertEqual(set(r.trades.side), {"BUY"})

    def test_pending_buy_canceled_when_membership_ends_before_fill(self):
        m = fixture(membership=[[True, True], [False, True], [False, True],
                                [False, True], [False, True], [False, True], [False, True]])
        r = self.run_with_market(BuyOnce, m)
        self.assertNotIn("AAA", r.strategy.portfolio.positions)
        self.assertFalse((r.trades.ticker == "AAA").any())
        self.assertEqual(list(r.trades.ticker), ["BBB"])

    def test_zero_minimum_allows_small_trade(self):
        r = self.run_with_market(TinyTrade, fixture())
        self.assertEqual(len(r.trades), 1)
        self.assertEqual(r.trades.iloc[0].ticker, "AAA")
        self.assertGreater(float(r.trades.iloc[0].value), 0)

    def test_large_minimum_suppresses_small_nonzero_target(self):
        class Threshold(TinyTrade):
            min_trade_bps = 5
        r = self.run_with_market(Threshold, fixture())
        self.assertEqual(len(r.trades), 0)

    def test_full_exit_ignores_minimum_trade_threshold(self):
        class ThresholdExit(BuyOnce):
            def on_day(self, ctx):
                if ctx.i == 2:
                    self.min_trade_bps = 20000
        m = fixture(membership=[[True, True], [True, True], [True, False],
                                [True, False], [True, False], [True, False], [True, False]])
        r = self.run_with_market(ThresholdExit, m)
        self.assertEqual(list(r.trades.side).count("SELL"), 1)

    def test_report_explicit_utf8(self):
        r = self.run_with_market(BuyOnce, fixture())
        with tempfile.TemporaryDirectory() as td:
            out = r.report(out_dir=td)
            p = Path(td)
            for name in ("summary.txt", "summary.json", "report.html"):
                self.assertTrue((p / name).exists(), name)
                (p / name).read_text(encoding="utf-8")
            self.assertIn("→", (p / "summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

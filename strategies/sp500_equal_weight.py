
from qbt import Strategy


class SP500EqualWeight(Strategy):
    name = "SP500 Equal Weight Annual"

    start = "1999-01-04"
    end = "2010-12-31"

    cash = 10000
    universe = "sp500"
    benchmark = "SPY"

    schedule = "annual"
    schedule_when = "start"

    entry_lag = 1
    fill = "close"

    cost_bps = 0
    slippage_bps = 0
    cash_rate = 0

    min_trade_value = 0.0
    min_trade_bps = 0.0

    sell_if_not_eligible = False
    sell_if_not_member = True

    def on_rebalance(self, ctx):
        members = [
            t for t in ctx.m.tickers
            if ctx.in_index(t)
        ]

        ctx.log(
            f"Annual reconstitution: {len(members)} members"
        )

        ctx.equal_weight(sorted(members))


from qbt import Strategy


CANDIDATES_1999 = """
ABT ADP AMGN APD AZO BAX BCR-201712 BDX
BFI-199907 BLS-200612 BMC-201309 BMY
BNI-201002 CA-201811 CAH CSX DG-200707
ECL FDC-200709 FMCC FNMA GD GDT-200604
GTE-200006 HBOC-199901 IBM JNJ LLY LMT
MCO MDT MRK MSFT NEE NOC NSC ORCL PAYX
PFE PNU-200003 PSFT-200501 LIN RTN
RX-201002 SCI SGP-200911 SO SPGI
STJ-201701 TJX UNP USW-200006 VZ
WLA-200006 WMT WYE-200910
""".split()


class StephensSelect1999(Strategy):
    name = "Stephens Select 1999 Validated"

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

    sell_if_not_eligible = False
    sell_if_not_member = True
    
    min_trade_value = 0.0
    min_trade_bps = 0.0

    def initialize(self):
        self.selected = set(CANDIDATES_1999)
        self.first_review = True

    def on_rebalance(self, ctx):
        members = {
            t for t in self.selected
            if ctx.in_index(t)
        }

        if self.first_review:
            missing = self.selected - members

            if missing:
                raise ValueError(
                    f"Initial members missing: {sorted(missing)}"
                )

            self.first_review = False

        targets = sorted(members)

        ctx.log(
            f"Annual rebalance: {len(targets)} candidates"
        )

        ctx.equal_weight(targets)

    def on_day(self, ctx):
        removed = {
            t for t in self.selected
            if not ctx.in_index(t)
        }

        self.selected -= removed

        for ticker in sorted(removed):
            ctx.log(f"Index removal: {ticker}")


import sys
import numpy as np
import pandas as pd

from qbt.data import load_market


if len(sys.argv) != 2:
    raise SystemExit(
        "Usage: python validate_backtest.py path/to/trades.csv"
    )

trades = pd.read_csv(sys.argv[1], parse_dates=["date"])

m = load_market()

start = m.dates.searchsorted("1999-01-04")
end = m.dates.searchsorted("2010-12-31")

# Annual signals execute one trading day later.
annual_dates = set()

for year in range(1999, 2011):
    i = m.dates.searchsorted(f"{year}-01-01")
    annual_dates.add(m.dates[i + 1])

# Detect unexpected target-weight adjustments.
unexpected = trades[
    ~trades["date"].isin(annual_dates)
    & (trades["weight_after"] > 0)
]

print("\n--- TRANSACTION VALIDATION ---")
print(f"Total transactions: {len(trades)}")
print(f"Off-schedule adjustments: {len(unexpected)}")

if not unexpected.empty:
    print(unexpected.to_string(index=False))

# Identify the original portfolio.
initial = trades[
    (trades["date"] == m.dates[start + 1])
    & (trades["side"] == "BUY")
]

print(f"\nInitial positions: {initial['ticker'].nunique()}")

# Compare actual liquidations against index removal dates.
print("\n--- INDEX EXIT VALIDATION ---")

failures = 0
delistings = 0

for ticker in sorted(initial["ticker"].unique()):
    j = m.tidx[ticker]

    removed = np.flatnonzero(
        ~m.member[start:end + 1, j]
    )

    if not len(removed):
        continue

    removal_i = start + removed[0]
    removal_date = m.dates[removal_i]

    # Earliest tradable date after the removal signal.
    possible = np.flatnonzero(
        m.tradable[removal_i + 1:end + 1, j]
    )

    expected = (
        m.dates[removal_i + 1 + possible[0]]
        if len(possible) else None
    )

    exits = trades[
        (trades["ticker"] == ticker)
        & (trades["weight_after"] == 0)
        & trades["side"].isin(["SELL", "DELIST"])
    ]

    if exits.empty:
        status = "MISSING EXIT"
        failures += 1
        actual = None

    else:
        actual = exits.iloc[0]["date"]
        side = exits.iloc[0]["side"]

        if side == "DELIST":
            status = "DELIST - AUDIT SEPARATELY"
            delistings += 1

        elif actual == expected:
            status = "PASS"

        else:
            status = "TIMING MISMATCH"
            failures += 1

    print(
        f"{ticker:16} "
        f"removed={str(removal_date.date()):10} "
        f"expected={str(expected.date()) if expected is not None else 'N/A':10} "
        f"actual={str(actual.date()) if actual is not None else 'N/A':10} "
        f"{status}"
    )

print("\n--- SUMMARY ---")
print(f"Off-schedule adjustments: {len(unexpected)}")
print(f"Exit failures: {failures}")
print(f"Delistings requiring separate audit: {delistings}")

if len(unexpected) == 0 and failures == 0:
    print("SCHEDULE AND ORDINARY EXIT CHECKS PASSED")
else:
    print("INVESTIGATION REQUIRED")

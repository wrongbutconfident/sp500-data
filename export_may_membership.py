
import csv
from qbt.data import load_market

START_YEAR = 1999
END_YEAR = 2010
REVIEW_MONTH = 5

m = load_market()

previous = set()
rows = []

for year in range(START_YEAR, END_YEAR + 1):
    requested = f"{year}-{REVIEW_MONTH:02d}-01"
    i = m.dates.searchsorted(requested)

    if i >= len(m.dates):
        raise ValueError(f"No trading data for {requested}")

    review_date = m.dates[i]

    if review_date.year != year or review_date.month != REVIEW_MONTH:
        raise ValueError(f"No review date in {requested[:7]}")

    current = {
        ticker
        for ticker, included in zip(m.tickers, m.member[i])
        if included
    }

    if not current:
        raise ValueError(f"Empty membership on {review_date}")

    rows.append({
        "year": year,
        "date": str(review_date.date()),
        "count": len(current),
        "members": ",".join(sorted(current)),
        "added": ",".join(sorted(current - previous)),
        "removed": ",".join(sorted(previous - current))
    })

    print(
        f"{review_date.date()}: "
        f"{len(current)} members, "
        f"{len(current - previous)} added, "
        f"{len(previous - current)} removed"
    )

    previous = current

with open(
    "annual_membership_may.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nExported annual_membership_may.csv")

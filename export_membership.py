
import csv
from qbt.data import load_market

m = load_market()

previous = set()
rows = []

for year in range(1999, 2011):
    i = m.dates.searchsorted(f"{year}-01-01")

    current = {
        ticker
        for ticker, included in zip(
            m.tickers, m.member[i]
        )
        if included
    }

    added = current - previous
    removed = previous - current

    rows.append({
        "year": year,
        "date": str(m.dates[i].date()),
        "count": len(current),
        "members": ",".join(sorted(current)),
        "added": ",".join(sorted(added)),
        "removed": ",".join(sorted(removed))
    })

    previous = current

with open(
    "annual_membership.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("Exported annual_membership.csv")

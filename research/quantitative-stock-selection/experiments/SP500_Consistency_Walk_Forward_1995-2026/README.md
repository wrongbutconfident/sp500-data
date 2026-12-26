# S&P 500 consistency — annual point-in-time walk-forward, 1995–2026

Executed Dec 22, 2026. The main evaluation includes 31 complete years (1995–2025) and reports provisional 2026 through December 21 separately. No repository was modified.

## Frozen evidence and reproduction

The prior study's historical_cohort_audit.csv is copied verbatim as input/cohort.csv (every beginning-of-year member, 1971–2026). All 27,427 historical ranked security-years match the prior study's annual_rankings.csv (returns exactly; max percentile difference 1.42e-14). The first-day/base-day adjusted price marks were extracted from the same frozen 227 MB prices.parquet: SHA-256 188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68, identical to prior study manifest. input/first_day_marks.csv contains all extracted symbols, including those that may cease to be members at year boundaries. Input SHA hashes and package versions are in results/run_manifest.json.

To reproduce:
    python -m pip install -r requirements.txt
    python backtest.py
    python additional_audits.py
    python -m unittest -v test_backtest.py

No network needed for these steps. To regenerate the extracted prices, obtain frozen upstream release prices.parquet and no_trade_days.csv, verify hashes against prior_study_manifest.json, then run:
    python extract_marks.py --prices /path/prices.parquet --no-trade /path/no_trade_days.csv

The mutable upstream release may have changed; don't claim an exact re-extraction from a different hash. Prior study methodology, original manifest, 2026 supplied return extraction and the smaller frozen inputs are included. Raw daily Parquet is not duplicated.

## Rules

- The source security-series ticker is the identity key (including historical disambiguation suffixes); no present-day membership filter, no mapping historical labels to current tickers, no future minimum-history requirement. No complete PERMNO/issuer continuity reconstruction; share classes may remain separate.
- At the end of year y-1, rank each preceding calendar year by adjusted endpoint return among members active at its first trading day. Descending average ranks for ties, percentile 100*(N-rank)/(N-1). Strictly above 50 counts as a win. Unranked observations excluded. Top N are selected from membership active on the first trading day of y, with >=10 valid prior observations and ordering by above-median frequency, observation count, mean percentile, then ticker (all except ticker descending). These tie breaks were chosen by the analyst. Minimum observed selected frequency was 60%; no need to impose an extra >50% screen.
- Lookbacks expanding, 10, 20, 30 calendar years (not last N observations); 30-year lookback is truncated at 1971 until 2001. Common full-window comparison 2001–2025 provided. Equal weights or weights proportional to frequency (not proportional to rank or frequency minus 50%). Selection identical across both weight rules.
- Main first-close model: retain old weights from previous year-end mark through first trading day close; mark continuing old positions by adjusted first-close/base-close ratio. Rebalance at the first close, after prior-year rankings can be calculated. New/continuing target positions use first-close-to-audited-end returns. Initial 1995 begins in cash until first close, no final liquidation. At removals, realize audited end mark and hold proceeds in cash, no replacement or interest until next rebalance. Annual adjusted-close return convention implies reinvestment within the security; actual fills, taxes, distributions/merger proceeds not simulated. End-year price and first-day ratio not equivalent to raw executable close. Idealized previous-close entry sensitivity uses cohort returns but not a feasible same-close execution assumption.
- Unavailable entry mark: retain allocation in cash, never replace the target with future-known available returns. Absent end mark after valid purchase: primary 0% price return proxy (marked flat); stress -100% on that sleeve. Missing overnight mark: assume last value unchanged and tradable for bookkeeping, an uncertainty, not an observed fill. Separately stress complete loss on the unavailable overnight weight (approximate direct hit, fixed subsequent allocations/costs; not combined with endpoint stress to avoid double-counting). Missing-start status can be recovered at first close if first and end marks valid. Source's delisting and corporate-action estimates remain imperfect.
- Rebalance notional = sum of absolute changes in noncash weights from drifted first-close positions, i.e. buys plus sells. One-way turnover = half this gross amount (initial cash-to-stock is 50% on that definition). Cost rates 0, 10, 25, 50 bps PER dollar of gross stock trades. Also charge removal-sale notional at year-end using ending wealth; costs modeled multiplicatively/proportionally across assets rather than exact self-financing trade sizes. No market impact, tax or ETF fees. Published index gross, no simulated costs. EW500 proxy annual-rebalanced on same execution model, not official quarterly index.
- 2026: upstream strict first-day cohort, 503 ranked returns, through Dec 21. User attachment is an end-of-period roster (497 numeric, unknown dividend basis) and is used solely as a common-holdings comparison, not used to select or fill missing forward returns. 2026 is excluded from complete-year CAGR/risk and included separately in annual results.
- Metrics are annual sampling only; annual-end drawdown cannot be compared to daily maximum drawdown. CAGR and vol computed solely on complete periods; historical subperiod figures chain returns from existing walk-forward portfolios, not fresh portfolio starts. No inference of statistical significance or future performance. Choice of strongest of 16 variants introduces selection bias.

## Primary results (1995–2025, first close, 10 bps per traded dollar)

10yr top 50 equal CAGR 12.0468%, ending $339,926 per $10k, annual volatility 16.67%, annual-end max drawdown -34.86%. Linear 11.8902%, $325,501. Annual EW benchmark 11.2745%, $274,322. Published cap benchmark 11.1414%, $264,334. Other 14 configurations underperform both benchmarks. Ten-year top50 equal CAGR 12.12%, 12.05%, 11.94%, 11.75% at 0/10/25/50 bps. Worst missing endpoint stress 11.99% and separate overnight-mark stress 11.93%, neither a guarantee against unknown delisting errors. 31 exits, eight last-trade/proceeds proxies. One missing end in 2017 (BCR-201712), two overnight mark years (KRB-200512 in 2006, BCR-201712 in 2018); no missing entries. On 2001–2025 common full-window comparison, the leading strategy CAGR 10.03% vs 9.48% annual EW and published cap index as recorded in summaries. Provisional 2026: 8.43% versus 12.47% annual EW and 8.59% cap.

## Files

- backtest.py, extract_marks.py, additional_audits.py, test_backtest.py: executable analysis and checks.
- input/: frozen cohort, first-day marks, benchmark annual decimal returns, prior methodology and manifest, extracted 2026 sheet rankings.
- results/performance_summary.csv: complete performance matrix across periods, execution modes, missing-end scenarios, cost cases and index.
- annual_results.csv: annual gross/net returns, overnight, turnover, exits, missing names and weights, cap return. Primary_annual.csv (lower-case filename) is subset at 10bps with compounded value. wealth_chart.png displays selected cases.
- holdings_audit.csv: every target and its observed score, prior evidence boundary and analyzed return; four execution/missingness scenarios.
- eligibility.csv: annual roster and eligible counts by lookback.
- missing_holdings.csv, exit_proxy_holdings.csv, overnight_mark_stress.csv: exceptions and sensitivity.
- 2026_attachment_comparison.csv and _holdings.csv: only matched holdings, normalized common weight returns, prior-close idealization for comparison; not equivalent portfolio return.
- run_manifest.json: input digests and versions.

## Benchmark sources

Calendar year total return (1995–2025, values as displayed rounded to 0.01 percentage points):
https://www.slickcharts.com/sp500/returns
2026 Dec 21 YTD total return 8.59% verified against index provider:
https://www.spglobal.com/spdji/en/additional-reports/all-returns/index.dot?parentIdentifier=df8ec300-24ad-4c70-81d3-a3cece0200e2&sourceIdentifier=index-family-specialization
Stock prices/membership: https://github.com/Johnbrick123/sp500-data/releases/tag/data
Prior research artifact: SP500_Annual_Percentile_Study_1971-2026.zip.

# Fundamental shortlist pilot — 58 present-day companies
A retrospective pilot using the supplied S&P500_subset.ods, 58 ticker/name rows, all exact ticker matches to the frozen data. No fundamental as-of-time data or historical screen is claimed. Severe survivorship and hindsight selection bias is intrinsic. Current names were handpicked with today's knowledge; comparison to the historical index and full-universe strategies cannot estimate a clean fundamental-screen alpha. Within-subset comparisons are more informative, but still conditional on this particular shortlist. A second major selection issue is that the preferred optimizer parameters were themselves chosen using the same historical price data.

## Fixed methods, no new parameter search
- Prior highest historical Sharpe configuration: 1-year volatility, 3-year correlation, equal target weights (50 holdings maximum), monthly assessments, per-swap 0.25% relative predicted total portfolio variance reduction required, three consecutive assessments confirming same first replacement pair before batch, 2.5% aggregate one-way weight drift full reset, full reset on support changes. Uses same selection optimizer as SP500_Adaptive_Selection_Deadband_1981-2026, with a smaller candidate universe.
- 25-stock sensitivity: identical method and threshold with max 25 holdings; chosen to leave meaningful selection room in a 58-name list.
- Calendar fresh-optimization controls at 1y/3y monthly and annual (50 and 25 stocks); separate 2y/2y annual minimum variance controls (50 and 25), and equal weights of all currently eligible names, refreshed monthly or annually, also with 2.5% weight deadband.
- Controls include the same full reset on scheduled selection. Equal-all controls do not rank stocks; only use same 3-year history requirement. Their engine 'discretionary_swaps' field records replacements due to fresh eligibility changes (not optimization decisions). 
- All variants model buys/sells at next available scheduled trading day close, signals through preceding close, current effective membership mask. Existing delisting, freeze and carried-price limits inherited from prior research; no independently verified merger consideration; prior mark on forced removal. Full selection reset deliberately matches the prior winning approach (previous sensitivity also considered selection-only execution but not applied here). No financial advice or recommendation, just historic research.
- Four independent start years 1981, 1999, 2011, 2019; full-year performance through 2025; 2026 provisional through Dec 21 separately. If fewer than 50 or 25 eligible, all eligible are held until more become available. Index-member primary: fixed modern list intersected with historical effective S&P 500 universe, no pre-index trades. Traded-universe sensitivity: omit historical membership restriction, permit eligible names based solely on historical price availability, no backfill before quote history, no forced index exit. It is more retrospective and not a point-in-time index strategy. Both models require finite complete trailing daily returns over both lookbacks. Evidence of first usable price data can differ from actual IPO or listing dates because source coverage is incomplete or linked across corporate actions.
- First monthly eligibility of at least 50 names is May 2018 with historical membership, Apr 2010 without. First full-year start with 50 is respectively 2019 and 2011. 25-stock strict start 1999 is chosen to keep 25 eligible. For 1981 or earlier entries using fewer than target, the optimizer often has no selection to perform. Detailed eligibility/average target/holdings in outputs.
- Tick labels exactly match dataset; source may stitch predecessor entities and may have coverage gaps. Independent verification of each historical identity/corporate action was not performed. The audit confirms new additions have complete history and (strict runs) actual effective membership, not that modern issuer identity or fundamentals existed unchanged.
- Transaction cost cases 0,1,5,10,25,50 bps per dollar transacted, not per round trip. Zero commissions not zero execution friction; taxes omitted. Daily metrics use same historical daily risk-free series; cash earns zero. Cap benchmark annual total returns from previous annual series; no cap daily risk metrics and first-day-close timing does not exactly match calendar-year benchmark. Previous full-universe results are same-date slices of its continuous 1981-initialized path, not separately reinitialized at each cohort start; useful descriptive benchmarks only.
- Primary comparison is within shortlist. Post-2011 traded 25 vs all and post-2019 member 25 vs all both showed higher Sharpe; 50 pruning generally changed little. Longer 1999 member 25 gave lower CAGR with reduced volatility; not consistent universal benefit.

## Reproduce
Requires Python 3.12, numpy 2.3.5 pandas 2.2.3 duckdb 2.0.1, g++. Source price file URL:
https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet
Frozen SHA256 188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68.
Release is mutable; a different hash will be rejected. All other inputs bundled, including prior reference path snapshots. User ODS unchanged.
    pip install numpy==2.3.5 pandas==2.2.3 duckdb==2.0.1
    g++ -O3 -march=native -shared -fPIC engine.cpp -o engine.so
    python prepare.py --prices prices.parquet --inputs inputs --prior-manifest prior_manifest.json --cache cache
    OPENBLAS_NUM_THREADS=1 python run.py --prices prices.parquet --inputs inputs --cache cache --ods 'S&P500_subset.ods' --prior prior --out rerun
    python audit.py --cache cache --out rerun

Results:
- summary.csv: 80 independent runs, 6 cost scenarios, full-period and annual data.
- eligibility.csv: per month eligibility counts.
- identity_audit.csv: source observed earliest/latest prices and membership.
- target_events.csv.gz: exact target set at each change.
- latest_targets.csv: last retained target from each independently initialized path (not same as actual position weights).
- full_universe_comparison.csv: prior continuous-path time slices.
- cap_benchmark.csv: annual series benchmark.
- paths_*.npz: gross daily factors, turnover and other audit fields; strategy labels, dates, fields included. Net return = gross_factor*(1-bps/10000*forced_turn)*(1-bps/10000*voluntary_turn)-1.
- support_audit.csv: 4,034 support changes, 10,981 added-name events, zero duplicate/nonmember(strict)/incomplete-history additions observed.
- manifest.json: ODS and frozen data fingerprints.
No repository modified.

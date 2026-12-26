# S&P 500 Sharpe 50 — point-in-time 1976–2026

Run Dec 22, 2026. 50 complete years (1976–2025) plus provisional 2026 through Dec 21. No repository changes.

## Reproduce offline
    python -m pip install -r requirements.txt
    python backtest_sharpe.py
    python audit.py
    python persistence_audit.py
All extracted inputs included. Optional extraction from original daily Parquet:
    python extract.py --prices /path/to/prices.parquet
Original file SHA256 188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68 matches prior study manifest. The GitHub release is mutable; obtain the same bytes for exact reproduction. Original raw daily source not duplicated in this bundle. Cohort and endpoint audit copied from original annual percentile study, and first-day marks expanded from 1995 to 1976 using same raw Parquet. Original prices/membership/exit-gap audit provenance in input/prior_study_methodology.md and manifest.

## Definitions
- Point-in-time first trading day S&P membership, prior five COMPLETE calendar years y-5 through y-1; stock may have been outside index during lookback. Dataset-wide market calendar = days with >=100 symbols as in prior study. Positive adjusted marks, exclude carried-patch and flagged no_trade_days. Daily return requires actual consecutive market-session marks. Each of five years requires every market-session return (including previous-year close for first session) and complete endpoints. Eligible count 383–493; 23,761 eligible stock-year signals. Same eligible universe for four signals, including finite score requirement, not future return availability.
- Treasury bill data: Federal Reserve Board H.15 daily 3-month secondary-market discount rate DTB3, retrieved FRED CSV. Lag to date strictly before prior trading date. Yield is converted to approximate risk-free interval return based on 91-day zero coupon bill price 1 - discount_rate*91/360, exponent actual elapsed calendar days/91. Not actual investable bill total-return series. No future rate or fill backward from future observations. Risk-free annual benchmark compounds corresponding interval rates; cash in simulation earns zero, in line with previous experiment.
- Daily annualized Sharpe = sqrt(252)*mean(daily adjusted return minus bill interval return)/sample SD(excess). Sortino = sqrt(252)*mean(excess)/root mean square negative excess (zeros for nonnegative days). Lowest volatility = negative annualized raw daily SD. Return = compounded trailing adjusted daily return. Top 50 each independently; equal 2%, stable ticker order breaks exact ties. Sufficient statistics from daily prices with no gap bridging. Signal deciles ranked ascending (10 best for each metric, including lower volatility); fractional boundary ties have proportional equal-stock exposure, hence nearby deciles may overlap.
- Annual execution first trading-day close after signal available; prior holdings marked from last close to first close, then rebalance; initial 1976 cash until first close. Drifted weights used to calculate turnover. Removal proceeds held cash to year end using inherited last trade/proceeds proxies; no same-year replacement. Untradeable entry allocation remains cash, no outcome-dependent replacement. Missing valid exit/end mark assumed unchanged, tested as total loss independently. Missing overnight mark assumed unchanged and liquidatable for bookkeeping; separate approximate stress treats unavailable marked weight as loss, holding subsequent allocations/costs fixed (not combined with endpoint stress). No taxes or slippage beyond modeled costs. Gross trade notional = buys + sells, turnover = half gross, cost applied to gross notional at 0/10/25/50 bps and to exit sale notional. Approximate proportional cost convention, no final liquidation. Cap index gross and includes first day of 1976; not a fee-adjusted ETF. Annual EW benchmark matches first-day membership/execution, not official quarterly equal-weight index.
- 2026 not annualized, only provisional YTD. Source prices reach Dec 21; published cap index same cutoff. Attachment end-period roster not used for this point-in-time run.
- Annual portfolio metrics: annual returns (not daily), year-end maximum drawdown (not actual intrayear max), Sharpe/Sortino using compounded annual bill proxy. Monthly/daily portfolio drawdown not computed; daily stock signals are true daily statistics. Forward return IC is Spearman of score vs upstream full-year stock return on valid outcomes, not first-close return (diagnostic only). Forward volatility IC uses only stocks with full next-year daily coverage, excluding exits/missing data; conditional and subject to future coverage selection, never used in construction. Signal persistence is consecutive-year Spearman among shared eligible stocks grouped by decade. Rolling windows overlap, so persistence is partly mechanical. Top50 overlap separately reports membership overlap. Spread t-tests unadjusted for serial correlation and multiple comparisons.
- Prices contain multiple source splices, historical ticker reuse, carried marks. Original series identity retained, no full CRSP PERMNO issuer reconstruction, separate share classes possible. Very large raw source returns flagged in selected trailing window; not silently winsorized. One top50 selected signal-year contains >100% daily move; audit file identifies. Suspensions file flags 132 selected stock-year rows with no_trade_days in calendar year (could be after exit); no claim all were suspensions during holding period. Last-trade and merger proceeds proxies are not independently audited. 1976–2025 Sharpe50 69 removals, 23 proxy exits, zero missing entries, missing end in 9 years (10 stock positions total), missing overnight in 2 years. Worst endpoint stress yields 11.65% vs base 12.05%. Strict daily coverage helps but does not guarantee accuracy. Tests validate full coverage, RF lag, future perturbation invariance, date boundaries, membership, weights, fractional decile allocations and ranking against signals.

## Files
- extract.py: raw price and bill series to annual sufficient statistics, trading calendar, marks.
- backtest_sharpe.py: full strategy matrix, deciles, annual metrics and sensitivity.
- audit.py, persistence_audit.py: tests, selected security data, suspension/exception and persistence audits.
- input/: frozen cohort, extracted daily sufficient stats, risk-free raw rates and mapped intervals, first-day prices, no-trade records, cap benchmark and prior methodology/provenance.
- results/summary.csv: all performance metrics by period and sensitivity, main period 1976-2025, bps=10, stress_end=0 (cap index bps=0).
- annual_results.csv: all models' annual returns, costs/turnover, marks and exit counts with cash rate.
- signals.csv, eligibility.csv, holdings_audit.csv, top50_signals_holdings.csv: all annual scores, membership counts, all portfolio targets and outcomes; top50 score joined onto holdings.
- decile_spreads.csv, forward_rank_ic.csv, decade_forward_ic.csv, signal_persistence.csv, decade_rank_persistence.csv, top50_overlap.csv, forward_vol_ic_complete_year_only.csv: predictive tests and persistence.
- exceptions.csv, extreme_signal_selected.csv, suspension_flagged_holdings.csv, overnight_stress.csv: audits.
- manifest.json: frozen input hashes.

## Sources
Daily prices + historical membership: https://github.com/Johnbrick123/sp500-data/releases/tag/data
3-month Treasury bill discount rate: https://fred.stlouisfed.org/series/DTB3
Retrieved https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd=1970-01-01&coed=2026-12-21
Cap-weighted total returns: https://www.slickcharts.com/sp500/returns (2026 cutoff https://www.slickcharts.com/sp500/returns/details).

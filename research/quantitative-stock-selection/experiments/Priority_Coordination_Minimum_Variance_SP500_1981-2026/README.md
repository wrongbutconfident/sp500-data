# Event-conditioned priority portfolios: frozen S&P 500, 1981–2026
Research proof of concept, 2026-12-26. No independent confirmation; no live trading recommendation. Source data and previous experiments remain unchanged. This experiment extends the prior low-coordination universe and the exact earlier equal-weight minimum-variance implementation.

## Hypothesis and methods
At every first trading session of the year, restrict the candidates to contemporaneous index constituents with complete, consecutive, genuine adjusted-close daily returns over the preceding 1, 2, 3, 5 or 10 calendar years and nonzero volatility. All selection estimates end before the execution session. Estimate annualized sample covariance of simple total returns. For each priority mask, if at least 50 candidates qualify, optimize 50 entirely inside the mask; if fewer, lock every qualifying candidate and greedily backfill the rest by minimizing whole-portfolio variance, followed by constrained local swaps. If fewer than 50 eligible candidates exist, hold all. The objective is equal-weight portfolio variance w'Σw, including diagonal variances and all off-diagonal covariances. This is a heuristic (three seeds and bounded swap refinement), not a proven global optimum. No stock weights are optimized. Reuse exact prior daily execution and risk accounting: first-session close, 2.5% aggregate absolute weight drift deadband, forced membership exits, no replacements between annual selections, fees on traded dollars (0, 10, 25, 50 bp). Stale marks carried until quotes resume; exit at last available mark when no quote; delisting proceeds are not verified. These can bias comparisons. Benchmarks: theoretical equal-weight index daily, annual cap-weight benchmark (full period), daily cap-weight benchmark from available 1988 onward (common 1989–2025 comparison). Risk-free rate from prior frozen lagged T-bill calendar.

### Priority definitions
All event filters use the existing completed, nonoverlapping-within-series 21-session broad-market event ledger, 149 events including provisional 2026. They do not use sector-only events or 5/63-day windows. Qualification is first observed at close of a completed event, usable only after that date, permanent across later membership exits/reentries but annual entry requires current historical membership. Membership and observation requirements are checked at event close. 
* corr: previously archived bottom 20% event-relative correlation AND correlation <= 0.25; reproduced against every historical eligibility interval.
* event_beta: bottom quintile and beta <= 0.25 from daily stock log returns regressed on the leave-one-out equal-weight peer daily log returns in the event window; correlation reconstruction exact.
* adverse: positive cumulative stock return during a negative broad event with group simple return <= -10%.
* union: any of the three above.
* intersection: both corr and event_beta (possibly different past events).
* ordinary_event_beta: bottom quintile and signed ordinary prior 252-session beta <= 0.25 at the same event dates; sign recovered from archived negative-beta score.
* ordinary_annual_beta: lowest trailing prior-calendar-year daily simple-return beta vs frozen equal-weight benchmark (includes the stock), size matched to annual event_beta eligible pool; recomputed annually, not permanent.
* unrestricted: no priority pool.
* random_*: six seeded annually resampled random masks, same eligible cardinality as each event filter, with identical optimizer; one fixed seed per model-year, not a random sampling distribution.

## Results
70 selection paths; 280 strategy-cost paths; 1981–2025 completed years, 2026 through December 21 archived separately. Primary descriptive comparison 2-year covariance / 10 bp, selected to reproduce the established prior unrestricted control; other lookbacks exploratory. The earlier unrestricted control matches exactly across all four costs on CAGR, Sharpe, max drawdown and turnover. Five optimizer synthetic tests passed. All 3,220 annual selections and 161,000 holdings audited for maximal priority inclusion, unique names, size-matched pools, point-in-time eligibility and equal-weight sums. First qualifying identifiers: corr 1235, event_beta 1053, adverse 417, union 1272, intersection 1037, ordinary_event_beta 153; historical ticker identifiers not necessarily unique legal companies.
 
Full-period CAGR (%), 10 bp:

| Model | 1y | 2y | 3y | 5y | 10y |
|---|---:|---:|---:|---:|---:|
| unrestricted | 12.52 | 13.85 | 13.55 | 13.16 | 12.78 |
| corr | 12.67 | 13.58 | 14.55 | 13.70 | 13.19 |
| event_beta | 12.78 | 13.49 | 14.14 | 13.73 | 13.08 |
| adverse | 12.60 | 13.19 | 13.29 | 13.40 | 12.53 |
| union | 12.74 | 13.75 | 14.08 | 13.64 | 12.95 |
| intersection | 12.96 | 13.56 | 14.47 | 13.74 | 13.20 |
| ordinary_event_beta | 12.46 | 12.62 | 12.44 | 12.93 | 12.29 |
| ordinary_annual_beta | 12.69 | 13.97 | 13.35 | 12.86 | 12.86 |

At the primary configuration all event filters have lower CAGR and Sharpe than unrestricted (13.85%, 0.748). Ordinary annual beta improves slightly (13.97%, 0.757), not consistently for other lookbacks. At 3y, correlation (14.55%, 0.790) outperforms unrestricted (13.55%, 0.725) and matched random correlation pool (13.92%, 0.729); drawdown is -37.37%, vs -36.57% and -39.04%, respectively. Intersection also looks promising (14.47%, 0.785). Correlation likewise beats both controls on CAGR and Sharpe at 5y and 10y. This is exploratory and not independent; no primary event-filter paired difference survives Holm correction across 12 comparisons (two-sided 5-year block sign permutations, approximate due to dependence/regime changes). No statistical correction across the exploratory grid; multiple-testing and prior research reuse preclude validation. 
At 2y corr, event_beta, union, intersection, ordinary annual beta never need backfill over the 45 completed years. Adverse and ordinary_event_beta backfill in 21 and 23 years; average priority holdings 35.47 and 33.09. The experiment chiefly tests an expanding filter, not a small hard core, for the other models. A useful future test is event qualification expiry or repeat-count criteria, specified in advance on genuinely unseen events. No new hypothesis optimized here.
 
## Reproduction
Extract this archive as priority/ alongside the previous research inputs (workspace root). Python 3.12.16, numpy 2.3.5, pandas 2.2.3, pyarrow 25.0.1, g++ Debian 14.2.0-19. In a fresh environment install requirements and run from root:
```sh
python -m pip install -r priority/requirements.txt
(cd priority && sha256sum -c manifest.sha256)
python priority/test_optimizer.py
python priority/run.py
python priority/summarize.py
```
The prior engine snapshot is included for inspection, plus exact prior benchmark/risk-free calendar and summary. Large upstream datasets are not duplicated. See source_manifest.json for exact archive IDs/hashes and expected input paths. The original coordination archive contains prepare.py and its own data manifest; follow its README for recovery of coord/inputs if not included. Verify hashes before execution. Concatenate the frozen price parts in listed order into prices.parquet. Keep no_trade_days.csv next to it. Extract coordination and low-coordination archives to coord/ and universe/ (verify the listed paths). The original adverse archive is provenance for frozen data. Source files are not edited by this experiment. The results include annual and daily paths, annual holdings, removals, eligibility counts, event-specific regression audit, first qualification dates, all costs and lookbacks, paired comparisons, synthetic test log and prior-control cross-check. Archive manifest excludes compiled shared binary and cache. Reproduction may show insignificant floating-point differences across BLAS/compiler systems.
 
## Limitations
The frozen membership history reduces survivorship/lookahead bias but ticker mapping, missing securities, reconstructed historical data, adjustment restatements, membership effective dates, corporate actions, stale liquidations, and delisted returns remain unresolved data quality concerns. Full-history completeness is enforced only in trailing selection windows; historical membership filters do not certify that all missing data are unbiased. A stock can enter on one noisy event and stay forever; event and annual observations are dependent. Random controls are one draw per model-year. Costs exclude spread/impact/taxes beyond fixed bp. All positive/negative market events were eligible for correlation and beta, not separate direction-specific strategy variants; adverse specifically uses major declines. No fundamental attribution or causality demonstrated.

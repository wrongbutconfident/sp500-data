# Volatility Response Identification (VRI)
2026-12-26; exploratory price-only extension of Market Disturbance Response Identification (MDRI). Separate branch, no changes to earlier archives. No recommendation or independent validation.

## Question and fixed primary design
Does a company's ordinary volatility respond persistently to changing market volatility, and does this improve forecasts of subsequent realized volatility? Distinguish conditional knowledge of market volatility (oracle diagnostic) from forecasts using only lagged inputs. Four fixed paired monthly comparisons, each on cross-sectional Spearman IC and mean absolute log-volatility error: (1) five-year elasticity model vs constant mean log monthly vol using same 60 months, (2) lag-market ARX vs stock-only AR(1), (3) fixed combined event/elasticity forecast vs trailing 252-day realized volatility, (4) combined event/elasticity vs ordinary beta/elasticity combination. Evaluation January 2011–December 2025 (reused historical period), equal weight years and calendar months within years. Paired IC gain and reduction in mean absolute error positive = better. Exact sign flips across five three-calendar-year blocks, approximate dependence treatment, Holm family of eight tests. No parameter search, no independent validation. All other models, state groups, annual and persistence diagnostics secondary. Forecasts at preceding month-end close. Incomplete December 2026 excluded; completed 2026 months descriptive only. Portfolio application gated on positive correction-supported improvement; not run.

## Inputs and measured fingerprints
Existing frozen adjusted daily simple-return panel converted to logs, point-in-time historical S&P 500 membership, daily equal-weight benchmark from same data (contains the target, not strictly leave-one-out; mechanical dependence possible); prior MDRI completed broad event ledger. Source hashes verified. At each origin restrict stock roster to membership at origin close, retain outcomes even if stock leaves index, do not require future availability. Trading history prior to membership is permitted when observable, e.g. pre-entry data. Month labels nonoverlapping; per-month realized volatility sqrt(252)*sample SD of daily returns, at least max(15,90% of month) paired observations; nondegenerate variance. Monthly calibration requires at least 36 of past 60 months. 252-session ordinary daily beta, correlation/covariance, total and residual vol; conditional daily up/down beta min 40 paired sign observations. Ordinary 252-day stats require 227 pairs; 63-day stats require 57. Prior event beta mean in each polarity from member-at-start events completed by origin, same ticker within prior five calendar years, min 2 per direction, no future data. All models use identical matched observed cohorts within each comparison, missing labels no fill. Stale/adjustment/delisting/ticker mapping limitations inherited; point-in-time membership reduces but does not eliminate survivorship issues.

* Level elasticity: OLS log(monthly stock annualized SD) = intercept + elasticity * log(monthly market annualized SD). Log-log elasticity relates multiplicative changes, association not causal impulse.
* Change elasticity: OLS first difference of log stock vol on first difference of log market vol. Asymmetric change slopes fit positive and negative components separately, plus one-month lag of market change (with intercept). This yields measured rising/falling response and lag coefficient, not causal response latency.
* Residual persistence: AR(1) coefficient of residual from level elasticity regression, not return residual vol. Daily residual risk separately derived from daily market regression, variance decomposition. 
* Future 36-month fingerprint persistence: preceding 60m features vs subsequent 36m independently fitted, min 24 complete months for future, annual January forecast origins 2011,14,17,20,23 (nonoverlap and entirely through 2025); future columns labels only. Cross-sectional ranks averaged across five origins, descriptive and low sample. No data from future fit enters forecasts.

## Forecast models
* baseline252, baseline63 = trailing realized daily annualized volatility, logged; baseline21 = last completed actual calendar month's log realized volatility (not exact 21 days); baseline_mean60 = mean historical log monthly vol of same 60 calibration observations.
* elastic = fitted intercept + slope times last completed log market vol, using last market month as a simple forecast. ar1 = lagged stock log vol only; arx = lagged stock and market log vol, stock-specific fits min 35 observations.
* beta_model = log sqrt(residual annualized daily variance + trailing daily beta squared times forecast market variance). Market forecast last completed month's realized volatility. event_beta_model blends ordinary beta and mean of two independently observed polarity event beta means, equal weights, same residual variance. Residual variance not recalibrated for altered beta, limiting interpretation.
* ordinary_joint and joint = equal geometric combination (mean log prediction) of elastic and ordinary beta model or event-beta model, respectively, fixed weights. No optimized weights. 
* oracle variants use realized current market vol, unavailable at forecast origin, NOT tradable predictions. Annual secondary forecast: Jan origin, target full calendar-year realized daily vol; baseline252 vs trailing 252 log vol plus elasticity times log ratio of trailing 63-day / trailing 252-day market volatility; oracle uses target realized market annual vol in ratio (not a forecast). Complete through 2025.
* Stress = actual monthly market volatility above prior 60-month 80th percentile (min36) known at target end, diagnostic conditional stratification only. Secondary common cohort includes all models, including prior event score availability; matched paired primary cohorts may be larger.
* Post-primary sensitivity fixed additional ordinary baselines: arithmetic mean of prior 12 *log* monthly realized vol (geometric mean on original scale, min 9) and daily squared-return EWMA with fixed .94 and .97 decays over trailing 252 observations (normalized valid weights, min 227). Motivated by bias difference in annual vs monthly target; exploratory, no claims from grid. No external forecasts or price returns used to tune parameters.

## Results
282,089 company-month origins, 281,431 actual vol observed, 563 distinct origins December 1979–October 2026 (January 1980–November 2026 labels), 658 missing labels. 180 evaluation months across 15 years. Six synthetic tests and independent 100-row membership/timing/feature audit passed.
 
Distribution of volatility elasticity among historical stock-month observations through 2025: 10/25/50/75/90 pct .242/.369/.508/.633/.742. First-difference elasticity median .430, rising .484, falling .388, lag .008, residual persistence .197. Repeated observations not independent, not per-company equally weighted. Forward 36-month rank ICs from nonoverlap origin sequence: level elasticity .359, change .266, residual persistence .159, falling .105, rising .092, lag -.017. Baseline trailing vol's IC with future level elasticity -.054. These are descriptive, no significance claim.

Common matched 467 names/month average (2011–2025):
| Model | Spearman IC | MAE log volatility |
|---|---:|---:|
| 252-day ordinary | .655 | .333 |
| 63-day ordinary | .638 | .311 |
| last completed month | .554 | .339 |
| 60m mean | .613 | .343 |
| elasticity | .625 | .309 |
| ordinary beta/residual model | .652 | .301 |
| ordinary joint | .664 | .291 |
| joint with event beta | .658 | .293 |
| mean log monthly vol, 12m (post-primary) | .671 | .304 |
| EWMA .94 (post-primary) | .593 | .314 |
| EWMA .97 (post-primary) | .633 | .306 |
| oracle joint (unavailable at origin) | .665 | .238 |

First three primary paired comparisons have positive mean IC and MAE gains, but no positive Holm p below .05 (smallest .5 for joint MAE; uncorrected .0625). Introducing historical event beta slightly harms ordinary joint in both metrics. Stress months (35 in 9 years) ordinary joint IC .702 vs 252-day .673, MAE .365 vs .378 (year-weighted); this is conditional retrospective, no trade claim. Oracle markedly lowers absolute errors (market uncertainty matters). Annual target IC 252-day .775, 63-day .730, elasticity annual .773, oracle .777; annual MAE .296/.313/.303/.168 respectively. One-year ordinary risk rank remains very competitive; monthly mean 12 outperforms dynamic variants in rank on common cohort; ordinary joint improves absolute level rather than rank. No statistically supported incremental advantage, no additional portfolio backtest. Candidate table illustrative only; unequal membership/history, absent tickers not inferred.

## Reproduction
Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, pyarrow 25.0.1. Follow predecessor event study archive README to restore coord/inputs (from [Event_Conditioned_Synchronization_1980-2026.zip](https://drive.google.com/file/d/1IcSh4E6EmvrsVBf-H1iC0nOKhg0qYYqy/view), sha256 552e64a9aae25bfd6b8bf31faf5e17c063224d22867138fa6af5dc357c2ecf7e, and frozen adverse archive). Retrieve prior [MDRI_fingerprints.parquet](https://drive.google.com/file/d/1IPrZUpAJ2j8tCkEPDJh1ST7bDLfYZ2_x/view) to mdri/results/fingerprints.parquet; SHA256 5976071ddfbca9668be9eacf40d971673d17f0f0bf2d913981c81b53cd753c2d. No upstream modification. 
```sh
python -m pip install -r volatility_response/requirements.txt
OPENBLAS_NUM_THREADS=1 python volatility_response/test_experiment.py
OPENBLAS_NUM_THREADS=1 python volatility_response/experiment.py
OPENBLAS_NUM_THREADS=1 python volatility_response/evaluate.py
OPENBLAS_NUM_THREADS=1 python volatility_response/annual.py
OPENBLAS_NUM_THREADS=1 python volatility_response/sensitivity.py
OPENBLAS_NUM_THREADS=1 python volatility_response/audit.py
```
See audit.json, integrity.json, manifest.sha256 and DETAILS.md for archive restoration. Numerical results may differ negligibly across versions/BLAS. Prior branch head a37d227680b339c317bdfd56262d93fe9860ad44; new branch only. 

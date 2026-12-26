# Robust predictive covariance / portfolio noise cancellation
2026-12-26. Exploratory frozen historical S&P 500 experiment; no independent validation or investment recommendation. Extends the completed MDRI and VRI research, preserving archives. Aim: forecast risk levels and relationships, then compare historical equal-weight min variance against conditional/robust covariance matrices.

## Fixed before observing outcomes
Primary same-universe comparison 2 calendar-year correlation lookback, 10 bps cost per dollar bought/sold, 1981–2025 complete years. Ten alternatives vs exact historical covariance control, primary outcome mean paired annual realized portfolio-volatility reduction; approximate exact sign-flip across 15 nonoverlapping 3-year calendar blocks, Holm across 10 hypotheses. CAGR, Sharpe, drawdown, conditional stress, costs and 3/5-year alternatives secondary; prior historical grid reused, no independent holdout and no winner selection. Matrix forecast diagnostics separately evaluate one-year held-out realized daily covariance (not a future input), excluding unavailable pairs/stocks only from diagnostic, not from portfolio membership. No growth forecasts.

## Universe and unchanged execution
Use predecessor priority/run.py setup, engine.cpp execution and metrics. S&P 500 constituents on first trading session of each year, complete genuine consecutive adjusted daily simple returns for prior 2/3/5 calendar years, nonzero volatility. Each model at given lookback has identical eligible pool; 50 equal-weight stocks (or fewer if unavailable), annual selection before execution-day returns observed, first-session close, daily 2.5% aggregate one-way drift deadband, forced exits and no intra-year replacements, stale marks carried, unquoted exits at last available mark, no verified delisting proceeds. Four costs 0/10/25/50 bps on traded dollars; lagged T-bill risk-free calendar and same daily EW/available cap benchmarks, annual cap benchmark. For 2026 only through prior frozen calendar Dec 21. Original historical-optimizer greedy three seeds + 40 local swaps; not a guaranteed global solution. No current prices or account use.
 
## Covariance construction
Use sample annualized daily simple return covariance Q = 252 cov(r). C = correlation of Q. One-year stock vol v1 from prior calendar year; vmonth geometric mean of 12 nonoverlap prior calendar-month annualized daily vol (min15 sessions). S&P benchmark frozen daily equal-weight includes target; not causal factor attribution. Fixed models:
* historical: Q.
* vol1_corr: diag(v1) C diag(v1).
* monthly_corr: same with vmonth.
* shrink: v1 x 75% C + 25% constant off-diagonal correlation (mean of all offdiags, PSD target) x v1.
* factor: prior-year ordinary beta vs EW market; residual daily returns using those coefficients across longer correlation lookback; residual correlation times trailing-year residual vol, plus outer(beta,beta)*prior year market variance. PSD by construction; no forecast of expected returns.
* scenarios: use 60 most recent *completed* calendar months of EW market volatility (simple daily returns), split into terciles, scenario level = median vol in each state. Classify past training dates by their respective month's realized vol vs pre-origin tercile cutoffs (training-only labels). State-specific correlation from training daily returns in state, shrunk 50% to unconditional C; when state <20 days use unconditional C. Elasticity retrieved from previous VRI monthly fingerprint row with origin exactly preceding close (60 trailing months of log monthly vols); prior timing checked. If unavailable, use current eligible cohort median (fallback .5 only if all missing); slopes clipped [0,1.5] as fixed stability assumption. Scenario asset vol = v1*(scenario market vol/prior-year daily market vol)^elasticity. This uses log-volatility elasticity inferred from daily log returns with simple-return risk scales, an approximation; no event beta used (earlier evidence did not favor it). Scenario covariance = diag(sigma_state) C_state diag(sigma_state), PSD. 
* scenario_normal, scenario_high: median- or high-state covariance only.
* scenario_mean: equal-weight average of three state covariances; not forecast state probabilities.
* scenario_max: directly minimize maximum absolute portfolio variance over three states.
* scenario_balanced: normalize each scenario by its universe average diagonal variance, then minimize worst relative variance. Avoids single high-vol state dominating; objective dimensionless, not absolute risk.
* empirical_max: alternate robust control: each state-specific empirical covariance shrunk 50% to unconditional Q, no elasticity or predictive vol. Direct maximum over three matrices.
For robust models use C++ greedy/swap direct maximum, initialized from fixed individual-state and historical/mean supports; at most 40 swaps per seed. Must not worsen best seed's objective, verified. No optimization over continuous weights. Worst-case actual high-vol state can dominate (not assumed). Synthetic conflicting-state example tests direct minmax; PSD checks. 
 
## Evaluation
Pairwise covariance and stock-vol rank/MAE diagnostic uses only forward names with full consecutive observations over remaining year, including names that exit if quotes survive; first execution-day return excluded. This diagnostic is conditional on forward completeness, so can suffer selection bias; not used for stock selection. Scenario high/normal are conditional rather than unbiased unconditional forecasts; compare descriptively, don't select from error grid. Stress dates classified retrospectively as months with market vol above prior 60-month 80th percentile, using previous VRI market volatility series, diagnostic not executable forecast. Report realized risk and returns under selected portfolios' actual stale/exit/rebalance path. 
Possible data limitations: delisting proceeds and corporate actions unverified, missing quotes, ticker mapping, membership effective dates, benchmark mechanical self-inclusion, finite state sample noise. Covariance as fluctuation objective not fundamental growth preservation. No independent empirical confirmation from 45 reused years even if descriptive gain.
 
## Reproduce
Python 3.12.16, numpy 2.3.5, pandas 2.2.3, pyarrow 25.0.1, scipy 1.17.0, g++ Debian 14.2.0-19. Recover [Priority_Coordination_Minimum_Variance_SP500_1981-2026.zip](https://drive.google.com/file/d/15FZDIUj7rLuq3QSNPRnRp5-Tt94UrQGQ/view), SHA256 c1a0ff3edfe1e8ab28d381a0de23a97fd67cb76061ba8efcde84d970f644d9e9, extract priority/ and follow its README/source manifest to restore prices.parquet, no_trade_days.csv, coord/inputs. Recover [VRI_Research_1980-2026.zip](https://drive.google.com/file/d/1OsdDNd-lb2mNSA33Qk7geVk96rv8CRBv/view), SHA256 609922af64a25605fc1f465dbdb2a77055ccf2febf8d1b3eccd766c9fcee4e44 and VRI monthly fingerprint parts as documented there; reconstruct volatility_response/results/monthly_fingerprints.parquet (SHA256 ae95185f80ca9356a99093ad535c71f8aca0dccd7577456cc1678b747b46444e), and market_volatility.csv. Existing predecessor code imported unchanged; local compiled .so regenerated by compiler. Source hashes in audit.json. From workspace root:
```sh
python -m pip install -r robust_risk/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python robust_risk/test_experiment.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python robust_risk/experiment.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python robust_risk/evaluate.py
```
Original branch head 5a280f32c2a38ec1492e63cd12e4ca1b61994458; new branch only. Verify manifest.sha256. Archive includes all daily paths, holdings, risk/scenario diagnostics, pairwise summary errors, annual results, test/audit files. No need to duplicate upstream raw prices. Scenario covariance values can be recreated exactly with source + calibration data; no huge full matrix dumps.

## Results
33 portfolio paths, 132 strategy-cost combinations, 46 annual selections each, 1,518 total annual selections and 75,900 holdings. Four synthetic checks passed. Prior unrestricted matched exactly across 2/3/5y x all four cost levels on CAGR, volatility, Sharpe, drawdown and turnover. Robust direct objectives never worse than best tested seed (risk_diagnostics.csv); no global optimum proof. Mean candidate elasticity availability 487.3 of 491.0 at 2y. 

1981–2025, 2-year correlation lookback, 10 bp:
| Model | CAGR | Volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| historical | 13.85% | 13.22% | .748 | -36.78% |
| vol1_corr | 12.99% | 13.28% | .688 | -42.67% |
| monthly_corr | 13.17% | 13.11% | .707 | -42.26% |
| shrink | 12.91% | 13.02% | .694 | -39.64% |
| factor | 12.65% | 13.02% | .676 | -41.03% |
| scenario_normal | 12.48% | 13.52% | .644 | -45.30% |
| scenario_high | 13.94% | 13.20% | .755 | -44.41% |
| scenario_mean | 13.43% | 13.33% | .714 | -44.62% |
| scenario_max | 13.83% | 13.18% | .748 | -44.41% |
| scenario_balanced | 13.75% | 13.16% | .743 | -44.21% |
| empirical_max | 13.25% | 13.24% | .707 | -40.19% |

No positive primary risk reduction survived Holm. Factor had 0.152 percentage-point paired annual volatility reduction, 26/45 years improved, nominal p .0458, Holm .4584; shrink .141pp nominal p .118, Holm 1. All scenario-max variants worsened mean paired annual vol relative to prior control although pooled daily vol marginally reduced for two fingerprint scenarios, reflecting different annual weighting. At 2y modeled worst-state vol averaged 11.13% max vs 11.89% historical (average within-year ratio reduction 6.57%). High-state worst in 44/45 years, max vs high supports average overlap 49.31/50. Historical vs max overlap 35.4/50. Yet realized stress-day annualized vol 21.15% vs 21.35%, whole-path DD materially worse. 5y monthly_corr 13.57% CAGR, .731 Sharpe vs 13.16%, .702 historical, but not corrected independent selection; DD -37.26 vs -36.54%. 

Fixed complete-case forward matrix diagnostics (2y, average 475.6 names) baseline historical covariance IC .559, MAE .02905, vol IC .763, vol MAE .09122. Monthly-vol scaling IC .565, cov MAE .02517, vol IC .781, vol MAE .08314. Constant correlation shrink covariance IC .571, MAE .02939, vol IC .775. Mean scenario covariance IC .557, MAE .02566. Lower forecast error does not establish better optimized portfolio returns or risk due to optimization's sensitivity to errors near low-covariance tail. High scenario not intended to be ordinary-year predictor. 
 
Post-primary descriptive decomposition: from frozen daily return panel, take each annual selected support and omit names with missing forward observations (not executable; conditional complete case; changing names across models). Static equal-weight daily-return covariance, average individual realized volatility, pairwise correlation, diversification ratio = mean individual vol / portfolio vol, diagonal and off-diagonal components. Equal-weight annual average, not daily execution return. Historical (2y) 47.82 observed names, individual vol 24.91%, pairwise corr .236, diversification ratio 2.217, static portfolio vol 12.02%; scenario max 48.27 names, 25.02%, .237, 2.217, 12.04%; shrink 48.42 names, 23.18%, .263, 2.085, 11.86%; factor 47.49 names, 24.79%, .233, 2.238, 11.88%. Some reduction achieved by lower individual risk, not extra cancellation. No primary significance claim, no selection based on this diagnostic. Reproduce with `OPENBLAS_NUM_THREADS=1 python robust_risk/diversification.py`. 

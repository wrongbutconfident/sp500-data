# S&P 500 annual percentile study — 1971–2026

Exploratory, point-in-time security-series study. Run December 22, 2026. Historical data through 2025; 2026 explicitly provisional, sourced from the user's sheet and not assumed to be a complete beginning-of-year cohort or total-return series.

## Results and coverage

- 27,544 beginning-of-year member-years in 1971–2025; 27,427 ranked (99.575%).
- 117 historical member-years unranked: 97 unresolved carried endpoints, nine carried starts, five missing/nonpositive starts, five unresolved exit gaps, one missing/negative end.
- 202 historical exits use a nearby actual adjusted close (within 7 calendar days before scheduled exit); three use a documented next-trade raw-price gap within 30 days, applied to the adjusted carried value. These are mark/proceeds proxies, not audited merger consideration. 27,222 historical observations have ordinary endpoint prices.
- 2026 attachment: 499 rows, 497 numeric returns; HONA and FDXF missing. All numeric symbols map to active upstream labels after normalizing punctuation. 476 overlap with upstream first-day cohort, which has 503 names; 21 attachment-only and 27 upstream-only. The 2026 upstream sensitivity uses data through Dec 21, not the attachment's implied Dec 22. The two return definitions differ and the primary leaderboard preserves the attachment.
- Combined: 27,924 observations, 1,706 security-series labels, 1,017 with >=10 years.
- Classification: 8,484 sector-labelled and 6,675 industry-labelled observations out of 27,924. Industry observations in 2008 and 2014–2026 only; sector labels in 2009–2026. Not a 56-year industry study. No classification backfill from present-day classifications. 2026 uses dated end-of-period classification since the supplied roster is an end-of-period list. Some labels change definition or spelling; raw results preserve those labels, with a small explicitly harmonized sensitivity.
- Source classifications are retrospective Wikipedia archive/dated snapshots, not certified point-in-time GICS records. Old revisions can contain errors; class matching uses dated symbol equality after removing the upstream historical suffix, plus a small explicit rename list. It can miss old symbols and may misclassify recycled tickers. Unmatched labels remain unclassified. Class coverage is not random.
- Identity: source labels distinguish many ticker reuses; no independent audit of every corporate action or PERMNO. Exact crosswalk audit reports available CRSP PERMNO evidence, and flags any shared PERMNO. A separate issuer proxy combines five explicit share-class mappings (Alphabet, Fox, old 21st Century Fox, News Corp, Under Armour) and retains independent security labels otherwise. It is not a complete PERMCO/CIK reconstruction across 56 years.

## Method

1. Determine first and last market trading dates using dates with >=100 source observations; require source membership interval [start,end) active on first market day.
2. Divide adjusted closing price on last prior-year trading day into adjusted last-year close, or last member-day close if removed before year-end. Cash is held without interest after exit. No same-year additions. Base and endpoint must be available; carried endpoint is not a tradable quote. For removals only, if close is missing or carried, admit last actual price within seven calendar days except known unresolved long gaps. Explicit next-trade gaps of <=30 days and within year are adjusted using provided raw-price changes. This may misestimate delisting proceeds. No missing return imputation.
3. Rank descending with average ties, percentile = 100*(N-rank)/(N-1), best 100, worst 0. Only ranked returns form N. Check no duplicate (year, security), finite valid percentile, each year's mean = 50.
4. Security summaries use equal observations; top/bottom deciles >=90/<=10, above median >50, standard deviation sample-based. Mean return arithmetic; geometric mean observed-year return is not continuous ownership CAGR when observations are discontinuous.
5. Industry summaries include pooled stock-year statistics and equal-year means/frequencies (mean of annual industry means). Each security has equal weight within group/year. Industry family sensitivity maps exactly three potentially related label shifts; not certified equivalence. Decade persistence uses Spearman rank correlation across entities/groups with >=3 observations per decade (industry/sector >=3 years and >=10 member-years). All results descriptive, not forward-tested. Multiple comparisons and survival/selection on ten observations may inflate the upper tail.
6. Primary 1971–2026 includes supplied 2026. Strict-start-cohort sensitivity uses adjusted upstream 2026, and historical-only summary excludes 2026. Source price series may include errors and stale marks, early years rely largely on CRSP according to upstream documentation; no full independent CRSP validation.

## Files

- results/annual_rankings.csv: one ranked security-year, including rank, percentile, classifications/provenance, membership and endpoint data (where available).
- results/primary_leaderboard.csv and primary_median_leaderboard.csv: >=10 observations, sorted by mean and median. all_security_summary.csv includes all labels; security_decades.csv and security_decade_persistence.csv describe persistence.
- results/issuer_proxy_annual.csv and issuer_proxy_primary_leaderboard.csv: limited share-class consolidation sensitivity.
- results/industry_summary.csv, sector_summary.csv: raw classification tables, with annual and decade breakdowns and persistence. industry_family_sensitivity.csv combines three related label families.
- results/historical_cohort_audit.csv, status_counts.csv, yearly_coverage.csv, duplicate_price_keys.csv, security_identity_audit.csv: audit records, missing data, sources, and classification coverage.
- results/2026_supplied_rankings.csv, 2026_missing_returns.csv, 2026_roster_return_comparison.csv, 2026_upstream_start_cohort_sensitivity.csv: separate 2026 inputs and differences.
- results/historical_only_summary.csv, strict_start_cohort_leaderboard_1971_2026.csv, annual_top5.csv: alternate windows and winners.
- results/manifest.json: source file SHA-256 digests and runtime versions.
- rank_sp500.py: actual analysis that generated outputs; fetch_industries.py: archived Wikipedia retrieval script (some requests were unavailable/rate-limited; preserved verified CSV snapshots included).
- inputs: exact small source files and class snapshots needed to reproduce. The 227 MB price file is not included; obtain it from upstream. User's ODS included for local rerun.

## Reproduction

Python 3.12; pip install -r requirements.txt
Download prices.parquet into input/:
    curl -fL https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet -o input/prices.parquet
Check SHA-256 against results/manifest.json. The upstream release tag is mutable, so a later download may not match exactly; do not represent that as the frozen run. All other required inputs bundled, including the exact extracted classification snapshots. Use annual_rankings.csv to reproduce aggregate statistics even if newer source prices differ.
    python rank_sp500.py --input input --output rerun
    python -m unittest test_rank_sp500.py

## Source provenance

Prices, membership intervals, exit_gaps and no_trade_days downloaded from upstream release:
https://github.com/Johnbrick123/sp500-data/releases/tag/data
Documentation and CRSP label crosswalk:
https://github.com/Johnbrick123/sp500-data
https://github.com/Johnbrick123/sp500-data/blob/main/crsp_permnos.csv
Historical classifications: Wikipedia archive revisions identified in each input/wiki_YEAR.csv (cc-by-sa; see source URLs and revision IDs), and contemporaneous archived copies:
- 2024: hanshof/sp500_constituents commit 1a3afb733fd76f24b39d821e57651db071897e9d.
- 2025: hanshof/sp500_constituents commit 08dad25781d4c08cd902f99799914c660eb0d0e0.
- 2026 start: chinobing/historical_sp500_constituents commit b3359456c8441eaeca69f566ab24d98ca1f943c0 (not used by primary supplied 2026 classification).
- 2026 provisional end: fja05680/sp500 commit 3625e49f2b40ff2beb758af23f6be502ceef48dc, dated Dec 21.
No repository modified.

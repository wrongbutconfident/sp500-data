# Upstream synchronization review — 2026-12-26

Remote fork main `8670f1ecad186854b2edb3db58a5ccd3bf1ed971`, upstream main `581cba13dd68e3aaa2f742123ab54b0eafed9e8c`. The three existing branches are unchanged. Review performed against pinned refs.

| Fork branch | Fork-only commits | Upstream-only commits | Changed-path overlap with upstream |
|---|---:|---:|---|
| main | 0 | 5 | none |
| codex/historical-company-pilot-1999-05-03 (d4564e2) | 4 | 5 | none (only pilot_1999-05-03/) |
| revenue50-backtester (093fefd) | 1 | 5 | none (qbt engine/report, exports, strategies, tests) |

[Compare fork main with upstream](https://github.com/wrongbutconfident/sp500-data/compare/main...Johnbrick123:main).

## Five upstream commits

- [d2fbb0c](https://github.com/Johnbrick123/sp500-data/commit/d2fbb0cbecda1b9993098b6a9970b82ad0c09981): audit_dividends workflow appends `true` after parts loop; fixes false final shell exit status without changing actual job actions. Workflow environment uses existing secrets; no secrets read or workflow run.
- [23f03bf](https://github.com/Johnbrick123/sp500-data/commit/23f03bf21f99920a8db4aa226c8101f02079838a): historical component URL points to archive/ of unchanged legacy Norgate-style list, current fallback URL updated to renamed CSV; bridge_test same URL fix. Upstream reports its own bridge test equality except booked December 21 rebalance. We reviewed actual changed code, but did not fetch/rebuild external membership histories in this offline review.
- [4759851](https://github.com/Johnbrick123/sp500-data/commit/47598517bc84e4caee6639048af2e4ee648fdaf1): IP's new 1.118 vendor spin-related split event neutralized (split_factor=1) to keep existing spin-off corrections operative; provider had not rescaled pre-event close. This must be revisited if vendor backfills historical close rescaling.
- [5ac41b5](https://github.com/Johnbrick123/sp500-data/commit/5ac41b5433308c9bc11f17ffe934559d6c6763e1): reject returned series starting >30 calendar days after last index membership; Ansys ticker reused by unrelated ETF. IP dividend rescale divisor 0.894454383 corrects vendor earlier dividends (128 events per upstream), companion of split override. Delete both IP corrections together if vendor rescales history to consistent basis.
- [581cba1](https://github.com/Johnbrick123/sp500-data/commit/581cba13dd68e3aaa2f742123ab54b0eafed9e8c): 7,312 added fill rows for ANSS, 1996–2025, Tiingo source; 2025-07-16 series-end cap removes ETF stub. Membership grouped end becomes NaT if any open span, correcting rejoined current members formerly seen as ended. Upstream reports exact restoration from Dec19 release; upstream patch body is too large for the connector compare response. Its 7,312 insertions and commit explanation were inspected, but individual upstream CSV rows were not fetched or independently compared. Our frozen file already contains 7,312 ANSS rows, 1996-06-21 to 2025-07-16.

## Offline checks actually executed

Using actual pinned upstream fetch_prices.py and compute_adjusted.py routines, existing frozen parquet and simulated vendor fixtures, with no remote checkout or network data refresh:
- membership_spans(): 24 open/re-entry tickers corrected relative to old max-end implementation. All open members remain current.
- extracted actual nested keep(): reject 20-row ANSS late-start ETF stub; accept same series shape for current rejoined member.
- upstream series_end and apply_patches: remove synthetic 20-row ETF stub, restore 7,312 frozen ANSS prices using a synthetic fill table derived from frozen ANSS rows, recompute adjusted closes with max absolute difference 0.0. This validates mechanism, not the actual upstream giant patch's contents.
- actual rescale routine with upstream divisor and synthetic split override: IP 0.463/1.118 dividend restored to 0.463, split 1.118 reset to 1. No vendor-live spin-off event regression was run.
- 7/7 recovered-backtester unittest cases passed, overlaying revenue50's changed qbt engine/report and tests onto upstream unchanged qbt data, indicators and init modules (no qbt upstream modifications). Tests cover member exit, pending-buy cancellation, rebalancing, minimum trade thresholds and UTF-8 report.
- Historical-company pilot contains only research outputs; no overlapping code paths. No execution test of its qualitative research judgments is appropriate.
- Direct git network clone unavailable (certificate trust failure); no synthetic three-way merge worktree claimed. No live GitHub workflows, provider downloads, full integration build or newly published data verification performed.
- Full regression script `tests/upstream_regression.py` and test outputs supplied. Fetch pinned upstream scripts into a temporary folder and use the exact frozen raw datasets. Test script uses actual upstream code (not stub implementations of changed predicates).

## Recommendation (not executed)

1. Preserve original base refs and frozen data. Follow the upstream release digest separately, not only the repository commit. Fast-forward fork main to pinned upstream head after approval; no history rewrite necessary.
2. Inspect fresh release quality/guard reports and compare old/new per-ticker coverage, membership spans, no-trade flags, ANSS/IP returns and hashes. Validate expected changes; do not change old research artifacts.
3. Merge new main into revenue50-backtester and rerun 7 tests plus real-data engine validation with available historical marks. Merge into qualitative pilot only if continuing development; peer review its research outputs separately.
4. Merge main into dedicated research branch only if needed; archived results intentionally retain their source versions, including older unavailable raw SHA. Re-run chosen frozen strategy against separately named updated data; compare outputs and do not overwrite originals.
5. Do not merge experimental branches into main merely to sync upstream. Use reviewable PRs and retain prior commit IDs.

No existing branch was modified, no synchronization performed.

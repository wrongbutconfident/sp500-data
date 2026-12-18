# Recovery notes: modified Revenue 50-era backtester

**Source of recovery:** the preserved `sp500-data-main` working-copy folder in the project's Google Drive, compared against Johnbrick123/sp500-data commit `8670f1ecad186854b2edb3db58a5ccd3bf1ed971` (also the unmodified fork `main` when this branch was created). This branch preserves recovered bytes; changes were not recreated from conversation memory.

## Recovered source files

| File | Classification | Notes |
| --- | --- | --- |
| `qbt/engine.py` | Modified upstream | Configurable `min_trade_value` and `min_trade_bps`; index-membership daily forced exits; skip zero-weight orders for absent positions; explicit full liquidation; filter pending nonmember buys; distinguish absent rebalance from full target book. The backed-up `qbt/engine.py.bak` is byte-identical to the pinned upstream engine but is not committed. |
| `qbt/report.py` | Modified upstream | Explicit UTF-8 encoding on JSON, text, log and HTML writes; other report computation retained. |
| `strategies/stephens_select_1999.py` | Recovered local addition | Fixed historical candidate list, annual January rebalances, one-day lag, permanent index exits. **Not** a Revenue 50 revenue-weighted strategy, and its ticker/issuer identities remain subject to audit. |
| `strategies/sp500_equal_weight.py` | Recovered local addition | Annual index-member equal-weight experiment, one-day lag and membership exits. |
| `validate_backtest.py` | Recovered local addition | Exploratory transaction/exit audit for an existing output CSV, not a comprehensive automated acceptance test. Assumes January signals and only examines initial names for exits. |
| `export_membership.py`, `export_may_membership.py` | Recovered local additions | Historical membership exports; require externally acquired market panels and produce CSV files outside source control. |
| `tests/test_recovered_engine.py` | New regression tests | Seven offline synthetic checks for membership exits, cancelled buys, rebalance cadence, trade thresholds, full liquidation and UTF-8 report output. |

All source files above were uploaded from the preserved Drive working tree without editing. Git blob hashes of the recovered code:

- `qbt/engine.py`: `da7648f8dbaf92df57d6f973e4d6c649a207ffc0`
- `qbt/report.py`: `8ed509e0fb6b1d415b2bf48ffa5b62c381bc9165`
- `strategies/stephens_select_1999.py`: `82b8a19be2db5fcd1bf9aaea5c77eedcd5a655b4`
- `strategies/sp500_equal_weight.py`: `323f3abb9312c290248a9ff9bbd574067c3e1873`
- `validate_backtest.py`: `bad34a8d92a28a4f600b93e9f35701e1ce2a4aa8`
- `export_may_membership.py`: `c93a87c4187b132e9556998edc911b021fc2f331`
- `export_membership.py`: `8a028a2bea925c4fdd61756bae042dc799d4ce3b`

## Testing performed

Python 3.13.5, numpy 2.3.5, pandas 2.2.3. In a separate local staging tree containing recovered `qbt` modules, the original `backtest.py` entry point, recovered strategies and the new tests:

```sh
python -m compileall -q .
PYTHONPATH=. python -m unittest discover -s tests -v
```

Result: compilation successful, **7/7 new offline synthetic regression tests passed**. These tests do not download data. There was no independent upstream unit-test suite in the pinned source tree suitable for an offline unit run. Historical-data `validate_backtest.py`, source-backed `tools/bridge_test.py`, and full performance/price/exit replays were **not run** because the required historical panels and completed trades were not available in the isolated test environment. This is not proof of live or historical return correctness.

## Scope, attribution and rights

- Original upstream repository: https://github.com/Johnbrick123/sp500-data . Forking retains its commit history, original README and other upstream files. No upstream `main`, fork `main`, or upstream pull request was changed.
- **License ambiguity:** pinned upstream commit contains no `LICENSE`/`COPYING` file or explicit README license declaration. Therefore no software license was fabricated or asserted. Review rights before redistribution beyond the GitHub-hosted fork.
- No historical price/financial datasets, cached panels, generated reports/CSVs, credentials, `*.bak` files, or private research handoffs are included. Original `.gitignore` is inherited unchanged.
- Comparison covered the two altered `qbt` modules, the recovered additions, and selected unchanged code (including `qbt` core modules and the CLI). It is not a guaranteed exhaustive byte audit of every source file in the large working-copy archive.
- Open design questions: economic identity and membership accuracy, how to price halted/delisted securities, execution timing at membership boundaries, corporate-action cash accounting, index benchmark assumptions, and cross-platform dependencies. The old 1999 candidate strategy is not the future Revenue 50 fundamentals selection algorithm.

Re-run full historical checks when the immutable upstream market-data snapshot, dependency lock and accepted portfolio inputs are available. Keep all source and licensing decisions separately auditable.

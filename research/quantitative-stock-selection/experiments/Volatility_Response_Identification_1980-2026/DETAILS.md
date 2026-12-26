# Detailed monthly fingerprint archive
The compact research ZIP includes all code, tests, audit, aggregate/per-period forecasts, annual predictions and candidate samples. Monthly company-level records are in two separately uploaded byte parts (verify SHA256 before concatenation):
* [VRI_monthly_fingerprints.parquet.part00](https://drive.google.com/file/d/10mAhN5VBEl2gJQy-ZMCJKf1guP3cwTqE/view), 67,108,864 bytes, SHA256 eb070d5000f54c4dfc9b160be65aadad91a8762a8f802981ca643557441d9141.
* [VRI_monthly_fingerprints.parquet.part01](https://drive.google.com/file/d/1g8xIjSmD64bt_iEZCialBSYXtXWHKC4T/view), 22,040,161 bytes, SHA256 9ba1d7762ad81aeaa326e968bb823e2adbd140bba45d28bc8ce5dd0d695b602b.
```sh
cat VRI_monthly_fingerprints.parquet.part00 VRI_monthly_fingerprints.parquet.part01 > volatility_response/results/monthly_fingerprints.parquet
```
89,149,025 bytes, SHA256 ae95185f80ca9356a99093ad535c71f8aca0dccd7577456cc1678b747b46444e. Both parts verified against Drive metadata. Reconstruct or rerun before verifying full manifest. Code, per-period summaries and separate annual predictions in compact ZIP; large parquet not duplicated there. Future labels and oracle columns in parquet are explicitly retrospective. Do not use them as predictors.

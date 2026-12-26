# Full fingerprint datasets
The compact ZIP contains code, reports, event-level prediction outputs and example profiles. Two large parquet outputs are archived as separate Drive files. Restore into mdri/results/:
* [MDRI_fingerprints.parquet](https://drive.google.com/file/d/1IPrZUpAJ2j8tCkEPDJh1ST7bDLfYZ2_x/view), 79,514,345 bytes; rename to fingerprints.parquet, SHA256 5976071ddfbca9668be9eacf40d971673d17f0f0bf2d913981c81b53cd753c2d.
* [MDRI_causal_fingerprints.parquet.part00](https://drive.google.com/file/d/12KYW6fYLPU49dmlTmCoskbf0Yh8F3iku/view), 67,108,864 bytes; SHA256 3cc38e185202bb8aaf2afdd1101952b53bdde5b3547712541079b701050cd429.
* [MDRI_causal_fingerprints.parquet.part01](https://drive.google.com/file/d/1d48vPkJDcb7rhxjoRqWaPY3c6UQ9Gf7t/view), 56,289,822 bytes; SHA256 8175742ef0f2f79aea15d2d2d6f04d086e0abca1bf2206bf8621206f1f2828af.
Concatenate exactly in numbered order:
```sh
cat MDRI_causal_fingerprints.parquet.part00 MDRI_causal_fingerprints.parquet.part01 > mdri/results/causal_fingerprints.parquet
```
Final reconstructed 123,398,686 bytes, SHA256 79e0903f33d2039d5099fc7e721fc5501ab06c6dd84ebc2c2637179cdbe99be2. All three uploaded file hashes and sizes independently verified against Drive metadata. Core manifest includes both large reconstructed files; skip their checks until restoration or recomputation. Large records use Zstandard parquet with no additional lossy reduction.

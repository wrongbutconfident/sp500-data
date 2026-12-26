"""Optional provenance check: compare frozen CSV slices to original archived Parquet data.
Requires pyarrow (not needed for core experiment). Do not overwrite frozen inputs.
Usage: python extract_inputs.py /path/prices.parquet /path/benchmark.parquet
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from run import digest,I
def main(p,b):
    for path,sha in [(p,'f0a4a3f656cd9b2e22b5b9ef2eb1b83dc1181ca9767ec7fa01fba3563b0f2a4e'),(b,'c78b2068d03155076dbf15638fc2cee59096160f6683bbe5c32294efea69661c')]:
        if digest(path)!=sha:raise ValueError(f'Original hash mismatch {path}')
    frozen=pd.read_csv(I/'msft_daily.csv',parse_dates=['date']).set_index('date')
    raw=pd.read_parquet(p,filters=[('ticker','=','MSFT')]).set_index('date').sort_index()[frozen.columns]
    pd.testing.assert_index_equal(raw.index.as_unit('ns'),frozen.index,check_exact=True)
    assert (raw.source.to_numpy()==frozen.source.to_numpy()).all()
    np.testing.assert_allclose(raw.drop(columns='source'),frozen.drop(columns='source'),rtol=1e-10,atol=1e-13,equal_nan=True)
    market=pd.read_csv(I/'market_daily.csv',parse_dates=['date']).set_index('date')
    raw=pd.read_parquet(b).loc[market.index.min():market.index.max(),market.columns];raw.index.name='date'
    pd.testing.assert_index_equal(raw.index.as_unit('ns'),market.index,check_exact=True)
    np.testing.assert_allclose(raw,market,rtol=1e-10,atol=1e-13,equal_nan=True)
    print('Original archive hashes and numerical slices verified (CSV decimal rounding allowed).')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

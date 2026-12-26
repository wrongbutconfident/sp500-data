"""Apply documented Fortive spin-off return correction from upstream snapshot."""
import pandas as pd
p=pd.read_parquet('adjusted_prices_uncorrected.parquet')
z=pd.read_csv('large_moves_crosscheck.csv')
r=z[(z.ticker=='DHR')&(z.date=='2016-07-05')].iloc[0]
d=pd.Timestamp(r.date)
ratio=(1+r.yahoo_return)/(1+r.repo_return)
p.loc[p.index<d,'DHR']*=ratio
assert abs(p.DHR.pct_change(fill_method=None).loc[d]-r.repo_return)<1e-9
p.to_parquet('adjusted_prices.parquet')
print('DHR correction',d,r.yahoo_return,r.repo_return,ratio)

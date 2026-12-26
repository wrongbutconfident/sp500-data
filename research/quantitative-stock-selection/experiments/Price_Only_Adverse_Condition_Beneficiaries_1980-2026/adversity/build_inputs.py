"""Run from this directory against the exact prior snapshot files listed in manifest."""
import pandas as pd,numpy as np,hashlib,pathlib,json
from pathlib import Path
src=Path('..')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
expected={'prices.parquet':'f0a4a3f656cd9b2e22b5b9ef2eb1b83dc1181ca9767ec7fa01fba3563b0f2a4e','membership_intervals.parquet':'a68fc79922980db6545d2d23e2e2ad8ac90c0a03072efeeb3dcbe1f73349998b','no_trade_days.csv':'b02752ed51a1fa7b19b0f90771e28cc87a9e546da1e87d8fd559d669da383821'}
for n,h in expected.items():assert sha(src/n)==h
assert sha('world_prices.parquet')=='11e3cf9e17a529876641602ef6b5c4dbc0302ed50a425407844004be608ca62f'
W=pd.read_parquet('world_prices.parquet');D=W.index[(W.index>='1968-01-01')&(W.index<='2026-12-22')]
M=pd.read_parquet(src/'membership_intervals.parquet');names=sorted(M.ticker.unique());M.to_parquet('membership.parquet',index=False)
p=pd.read_parquet(src/'prices.parquet',columns=['ticker','date','adj_close','source'],filters=[('ticker','in',names)])
no=pd.read_csv(src/'no_trade_days.csv',parse_dates=['date'])
p=p.merge(no[['ticker','date']].drop_duplicates().assign(flag=True),on=['ticker','date'],how='left')
p=p[(p.source!='carried-patch')&p.flag.isna()&p.adj_close.gt(0)&np.isfinite(p.adj_close)]
assert not p.duplicated(['date','ticker']).any()
a=p.pivot(index='date',columns='ticker',values='adj_close').reindex(index=D,columns=names)
r=a.pct_change(fill_method=None).astype('float32')
r.to_parquet('sp500_returns.parquet',compression='zstd')
# Prior session membership prevents using an index change after the preceding close.
active=np.zeros(r.shape,dtype=bool);idx={t:j for j,t in enumerate(names)}
for z in M.itertuples():
 lo=D.searchsorted(z.start);hi=len(D) if pd.isna(z.end) else D.searchsorted(z.end)
 active[lo:hi,idx[z.ticker]]=True
prior=np.vstack([np.zeros((1,len(names)),bool),active[:-1]])
valid=prior&np.isfinite(r.values);N=prior.sum(axis=1);obs=valid.sum(axis=1)
ew=np.divide(np.where(valid,r.values,0).sum(axis=1,dtype='float64'),obs,out=np.full(len(D),np.nan),where=obs>0)
coverage=np.divide(obs,N,out=np.full(len(D),np.nan),where=N>0)
# Published return source benchmark; no price-only substitution.
cap=W['^SP500TR'].pct_change(fill_method=None).reindex(D)
b=pd.DataFrame({'cap':cap,'equal':ew,'ew_coverage':coverage,'ew_n':N,'ew_observed':obs},index=D)
b.loc[b.ew_coverage<.95,'equal']=np.nan
b.to_parquet('benchmark_returns.parquet')
# CALM held out, royalty names in 88 and CALM diagnostic panel
cal=json.loads(Path('CALM.json').read_text())['chart']['result'][0];assert cal['meta']['symbol']=='CALM' and cal['meta']['currency']=='USD'
dt=pd.to_datetime(cal['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None)
v=pd.Series(cal['indicators']['quote'][0]['volume'],index=dt,dtype=float)
c=pd.Series(cal['indicators']['adjclose'][0]['adjclose'],index=dt,dtype=float).where(v>0)
W['CALM']=c
world=pd.read_csv('candidates.csv').Symbol.tolist()
W[world+['CALM']].pct_change(fill_method=None).reindex(D).astype('float32').to_parquet('world_returns.parquet',compression='zstd')
print('SP series',len(names),'calendar',str(D[0]),str(D[-1]),'EW coverage',b.ew_coverage.dropna().describe(), 'bad EW days',sum((b.ew_coverage<.95)&(b.ew_n>0)), 'CALM',c.first_valid_index(),c.last_valid_index())
inputs=['sp500_returns.parquet','world_returns.parquet','membership.parquet','benchmark_returns.parquet','world_prices.parquet','candidates.csv','CALM.json']
Path('manifest.json').write_text(json.dumps({'prior_source_hashes':expected,'frozen_inputs':{f:sha(f) for f in inputs}},indent=2))

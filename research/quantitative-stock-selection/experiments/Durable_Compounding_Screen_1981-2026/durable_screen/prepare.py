from pathlib import Path
import pandas as pd,numpy as np,hashlib,json,sys
P=Path(__file__).resolve().parent;root=Path(sys.argv[1]);I=P/'inputs'
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
m=json.loads((I/'new_manifest.json').read_text());old=json.loads((I/'old_manifest.json').read_text())
for f,h in m['prior_source_hashes'].items():assert sha(root/f)==h
for f in ['world_prices.parquet','world_returns.parquet','candidates.csv','CALM.json']:assert sha(root/'adversity'/f)==m['frozen_inputs'][f]
assert sha(I/'calendar_rf.csv')==old['prior_inputs']['calendar_rf.csv']
cal=pd.read_csv(I/'calendar_rf.csv',parse_dates=['dt']);D=pd.DatetimeIndex(cal.dt)
mem=pd.read_parquet(root/'membership_intervals.parquet');names=sorted(mem.ticker.unique())
q=pd.read_parquet(root/'prices.parquet',columns=['ticker','date','adj_close','source'],filters=[('ticker','in',names)])
no=pd.read_csv(root/'no_trade_days.csv',parse_dates=['date']);q=q.merge(no[['ticker','date']].drop_duplicates().assign(flag=True),on=['ticker','date'],how='left');q=q[q.flag.isna()&q.adj_close.gt(0)&np.isfinite(q.adj_close)&q.source.ne('carried-patch')&q.date.isin(D)]
assert not q.duplicated(['date','ticker']).any()
sp=q.pivot(index='date',columns='ticker',values='adj_close').reindex(index=D,columns=names);del q
sp.to_parquet(I/'sp_prices.parquet',compression='zstd');mem.to_parquet(I/'membership.parquet')
w=pd.read_parquet(root/'adversity/world_prices.parquet');syms=pd.read_csv(root/'adversity/candidates.csv').Symbol.tolist()
j=json.loads((root/'adversity/CALM.json').read_bytes())['chart']['result'][0];assert j['meta']['symbol']=='CALM' and j['meta']['currency']=='USD'
dt=pd.to_datetime(j['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None);s=pd.Series(j['indicators']['adjclose'][0]['adjclose'],index=dt,dtype=float);v=pd.Series(j['indicators']['quote'][0]['volume'],index=dt);w['CALM']=s.where(v.gt(0)&s.gt(0)&np.isfinite(s));w.reindex(D)[sorted(syms+['CALM'])].to_parquet(I/'world_prices.parquet',compression='zstd')
manifest={f:sha(I/f) for f in ['sp_prices.parquet','membership.parquet','world_prices.parquet','calendar_rf.csv']};(I/'derived_hashes.json').write_text(json.dumps(manifest,indent=2));print('frozen derived prices',sp.shape,flush=True)

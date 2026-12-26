"""Build frozen price matrix from successful Yahoo chart JSON downloads."""
import pandas as pd,numpy as np,json,pathlib,hashlib
from pathlib import Path
root=Path('.')
a=pd.read_csv('candidates.csv')
a.to_csv('candidates.csv',index=False)
syms=list(a.Symbol)+['SPY','RSP','^GSPC','^SP500TR','^IRX']
p={};flags={};audit=[]
for t in syms:
 f=root/'long_world'/(t+'.json')
 d=json.loads(f.read_bytes())['chart']['result'][0];m=d['meta']
 assert m['currency']=='USD' and m['symbol']==t
 dt=pd.to_datetime(d['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None)
 assert dt.is_unique
 q=d['indicators']['quote'][0]
 adj=d['indicators'].get('adjclose',[{'adjclose':q['close']}])[0]['adjclose']
 s=pd.Series(adj,index=dt,dtype=float)
 v=pd.Series(q['volume'],index=dt,dtype=float)
 bad=(s<=0)|~np.isfinite(s)
 if t in list(a.Symbol)+['SPY','RSP']:bad|=(v<=0)|v.isna()
 p[t]=s  # raw valid marks
 flags[t]=~bad
 audit.append(dict(ticker=t,name=m.get('shortName'),exchange=m['exchangeName'],currency=m['currency'],first_date=str(dt.min().date()),last_date=str(dt.max().date()),rows=len(dt),bad_marks=int(bad.sum()),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
cal=p['^GSPC'].dropna().index
p=pd.DataFrame(p).reindex(cal);flags=pd.DataFrame(flags).reindex(cal).fillna(False).astype(bool)
p.where(flags).to_parquet('adjusted_prices_uncorrected.parquet')
p.to_parquet('unfiltered_prices.parquet')
pd.DataFrame(audit).to_csv('source_audit.csv',index=False)
rf=pd.read_csv(root/'DTB3_long.csv')
rf.to_csv('DTB3.csv',index=False)
print(pd.DataFrame(audit)[['ticker','first_date','last_date','rows','bad_marks']].to_string(index=False))
print('calendar',cal.min(),cal.max(),len(cal))

import argparse,pathlib,json,hashlib
import numpy as np,pandas as pd,duckdb
P=pathlib.Path
def h(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser()
 for n in ['prices','inputs','prior-manifest','cache']:p.add_argument('--'+n,required=True)
 a=p.parse_args();i=P(a.inputs);o=P(a.cache);o.mkdir(exist_ok=True,parents=True)
 expected=json.loads(P(a.prior_manifest).read_text());assert h(a.prices)==expected['price_sha256']=='188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68';assert h(i/'membership_intervals.parquet')==expected['membership_sha256']
 for f,d in expected['prior_inputs'].items():assert h(i/f)==d
 cal=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt']).sort_values('dt').reset_index(drop=True);dates=pd.DatetimeIndex(cal.dt);cal['di']=np.arange(len(cal),dtype=np.int32)
 c=duckdb.connect();c.execute('set threads=4');members=c.execute('select * from read_parquet(?)',[str(i/'membership_intervals.parquet')]).df()
 names=sorted(members.ticker.unique());idx={t:j for j,t in enumerate(names)};N=len(names)
 c.register('tm',pd.DataFrame({'ticker':names,'ti':np.arange(N,dtype=np.int32)}));c.register('cal',cal[['dt','di']]);c.register('no',pd.read_csv(i/'no_trade_days.csv',parse_dates=['date']))
 q=c.execute("""select cal.di,tm.ti,p.adj_close from read_parquet(?) p join tm using(ticker) join cal on p.date::date=cal.dt::date anti join no n on n.ticker=p.ticker and n.date::date=p.date::date where p.adj_close>0 and isfinite(p.adj_close) and p.source!='carried-patch'""",[a.prices]).fetchnumpy()
 px=np.full((len(dates),N),np.nan);px[q['di'],q['ti']]=q['adj_close'];del q;c.close()
 active=np.zeros_like(px,dtype=np.uint8)
 for row in members.itertuples():
  lo=dates.searchsorted(row.start);hi=len(dates) if pd.isna(row.end) else dates.searchsorted(row.end);active[lo:hi,idx[row.ticker]]=1
 r=np.full_like(px,np.nan)
 with np.errstate(invalid='ignore',divide='ignore'):r[1:]=px[1:]/px[:-1]-1
 good=np.isfinite(px).astype(np.uint8);factor=np.ones_like(px);last=np.full(N,np.nan)
 for d in range(len(dates)):
  valid=good[d].astype(bool);observed=valid&np.isfinite(last);factor[d,observed]=px[d,observed]/last[observed];last[valid]=px[d,valid]
 for name,x in [('returns',r),('good',good),('factor',factor),('active',active),('dates',dates.to_numpy()),('tickers',np.array(names)),('rf',cal.rf.to_numpy())]:np.save(o/(name+'.npy'),x)
 (o/'manifest.json').write_text(json.dumps(dict(price_sha256=h(a.prices),prior_manifest_sha256=h(a.prior_manifest),membership_sha256=expected['membership_sha256'],prior_inputs=expected['prior_inputs']),indent=2))
 print('verified and prepared',px.shape,dates[-1],flush=True)
if __name__=='__main__':main()

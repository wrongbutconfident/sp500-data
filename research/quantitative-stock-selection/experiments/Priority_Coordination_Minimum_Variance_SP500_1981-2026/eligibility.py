"""Event-conditioned beta and adverse-growth qualification. No future information."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,json
ROOT=Path(__file__).resolve().parent
def hashfile(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def load_qualifications(root):
 p=root/'coord';u=root/'universe/results'
 expected={'events.csv':'c0993e431310e5ddf6b94faaebc723d8efebf56425d21893a754917289e45d76','event_ledger.parquet':'f752ade303e9a63810a497b82d523e5423100fd98fc9d2ed8a7121f887dce3c7'}
 for f,h in expected.items():assert hashfile(p/'results'/f)==h
 for f,h in json.loads((p/'inputs/manifest.json').read_text()).items():assert hashfile(p/'inputs'/f)==h
 e=pd.read_csv(p/'results/events.csv',parse_dates=['start','end']);e=e[(e.scope=='market')&(e.window==21)]
 l=pd.read_parquet(p/'results/event_ledger.parquet',columns=['event_id','ticker','stock_log_return','event_correlation','beta','prior_complete'])
 l=l[l.event_id.isin(e.event_id)]
 m=pd.read_parquet(p/'inputs/membership.parquet');r=pd.read_parquet(p/'inputs/sp500_returns.parquet')
 allrows=[];correrr=[]
 for a in e.itertuples():
  z=l[l.event_id==a.event_id].copy().sort_values('ticker');names=z.ticker.to_numpy()
  act=set(m.loc[(m.start<=a.end)&(m.end.isna()|(m.end>a.end)),'ticker'])
  x=np.log1p(r.loc[a.start:a.end,names].to_numpy(dtype=float))
  valid=z.prior_complete.to_numpy()&np.isfinite(x).all(0)
  peer=(np.where(valid,x,0).sum(1)[:,None]-np.where(valid,x,0))/(valid.sum()-valid)
  xx=x-x.mean(0);yy=peer-peer.mean(0)
  with np.errstate(invalid='ignore',divide='ignore'):
   beta=(xx*yy).sum(0)/(yy**2).sum(0)
   corr=(xx*yy).sum(0)/np.sqrt((xx**2).sum(0)*(yy**2).sum(0))
  # Reconstruct exact event correlation (floating roundoff only).
  idx=np.isfinite(corr)&z.event_correlation.notna().to_numpy()
  if idx.any():correrr.append(np.max(np.abs(corr[idx]-z.event_correlation.to_numpy()[idx])))
  z['event_beta']=beta;z['ordinary_beta']=-z.beta
  z['end']=a.end;z['direction']=a.direction;z['market_return']=np.expm1(a.market_log_return)
  z['member_at_close']=z.ticker.isin(act);z['observed']=z.stock_log_return.notna()&z.event_correlation.notna()&z.member_at_close
  for c,flag in [('event_beta','beta_qualified'),('ordinary_beta','ordinary_qualified')]:
   q=z[z.observed&z[c].notna()].sort_values([c,'ticker']);k=int(np.ceil(.2*len(q)))
   z[flag]=z.index.isin(q.head(k).index)&(z[c]<=.25)
  z['adverse_qualified']=z.observed&(a.direction==-1)&(np.expm1(a.market_log_return)<=-.10)&(z.stock_log_return>0)
  allrows.append(z[['event_id','ticker','end','direction','market_return','observed','event_beta','ordinary_beta','stock_log_return','beta_qualified','ordinary_qualified','adverse_qualified']])
 q=pd.concat(allrows,ignore_index=True);assert max(correrr)<1e-8,max(correrr)
 q.to_parquet(ROOT/'results/event_beta_audit.parquet',index=False,compression='zstd')
 first={}
 for name,c in [('event_beta','beta_qualified'),('ordinary_event_beta','ordinary_qualified'),('adverse','adverse_qualified')]:
  first[name]=q[q[c]].groupby('ticker').end.min()
 corr=pd.read_csv(u/'qualification_events.csv',parse_dates=['end'])
 first['corr']=corr.groupby('ticker').end.min()
 intervals=pd.read_csv(u/'eligibility_intervals.csv',parse_dates=['qualified_on','eligible_start','eligible_end_inclusive'])
 assert intervals.qualified_on.eq(intervals.ticker.map(first['corr'])).all()
 f=pd.DataFrame(first);f['union']=f[['corr','event_beta','adverse']].min(axis=1)
 f['intersection']=f[['corr','event_beta']].max(axis=1).where(f['corr'].notna()&f.event_beta.notna())
 f.to_csv(ROOT/'results/first_qualification.csv')
 print('qualification counts',f.count().to_dict(),'max corr error',max(correrr),flush=True)
 return f,intervals
if __name__=='__main__':load_qualifications(ROOT.parent)

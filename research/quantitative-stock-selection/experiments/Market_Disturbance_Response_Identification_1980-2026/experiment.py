"""Market disturbance response identification: frozen event-conditioned fingerprint."""
from pathlib import Path
import hashlib,json,platform
import numpy as np,pandas as pd,pyarrow,scipy
from scipy.stats import rankdata
H=Path(__file__).resolve().parent; O=H/'results'; ROOT=H.parent
WINDOWS=(21,63,252,756,1260)
METRICS=['beta','corr','cov','exposure','lag_beta','peak_time','drawdown','post_return','recovery_days']
PRIMARY=['beta','corr','cov','exposure']
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def divide(a,b):
 with np.errstate(divide='ignore',invalid='ignore'): return a/b
def stats(x,y,mask=True,min_n=2):
 g=np.isfinite(x)&np.isfinite(y)&mask;n=g.sum(0)
 a=np.where(g,x,0);b=np.where(g,y,0)
 xx=np.where(g,x-divide(a.sum(0),n),0);yy=np.where(g,y-divide(b.sum(0),n),0)
 c=(xx*yy).sum(0);vx=(xx**2).sum(0);vy=(yy**2).sum(0)
 return {k:np.where((n>=min_n)&(vx>1e-15)&(vy>1e-15),v,np.nan) for k,v in dict(beta=divide(c,vy),corr=divide(c,np.sqrt(vx*vy)),cov=divide(c,n-1)*252,vol=np.sqrt(divide(vx,n-1)*252),peer_vol=np.sqrt(divide(vy,n-1)*252)).items()}
def peers(x, fixed=None):
 if fixed is None:
  valid=np.isfinite(x);count=valid.sum(1)[:,None]-valid
  z=divide(np.nansum(x,axis=1)[:,None]-np.where(valid,x,0),count)
  return np.where(count>=np.ceil(.9*(x.shape[1]-1)),z,np.nan)
 valid=np.broadcast_to(fixed,x.shape)&np.isfinite(x); count=valid.sum(1)[:,None]-valid
 p=divide(np.where(valid,x,0).sum(1)[:,None]-np.where(valid,x,0),count)
 return np.where(count>=np.ceil(.9*(fixed.sum()-fixed)),p,np.nan)
def response(x,y,direction,post=None):
 n=len(x);a=stats(x,y,min_n=n);full=np.isfinite(x).all(0)&np.isfinite(y).all(0)
 # Realized exposure, not a regression slope; denominator guard.
 a['exposure']=np.where(full&(abs(y.sum(0))>=.005),divide(x.sum(0),y.sum(0)),np.nan)
 a['lag_beta']=stats(x[1:],y[:-1],min_n=n-1)['beta']
 a['up_beta']=stats(x,y,y>0,min_n=5)['beta'];a['down_beta']=stats(x,y,y<0,min_n=5)['beta']
 a['asymmetry']=a['up_beta']-a['down_beta']
 cum=np.vstack([np.zeros(x.shape[1]),np.cumsum(x,axis=0)])
 a['peak_time']=np.where(full,np.argmax(np.where(np.isfinite(cum),direction*cum,-np.inf),axis=0)/n,np.nan)
 a['drawdown']=np.where(full,np.expm1(np.min(cum-np.maximum.accumulate(cum,axis=0),axis=0)),np.nan)
 a['stock_return']=np.where(full,np.expm1(x.sum(0)),np.nan)
 a['relative_return']=np.where(full,np.expm1(x.sum(0)-y.sum(0)),np.nan)
 a['post_return']=np.full(x.shape[1],np.nan);a['recovery_days']=np.full(x.shape[1],np.nan);a['recovered']=np.full(x.shape[1],np.nan)
 if post is not None and len(post)==21:
  ok=full&np.isfinite(post).all(0);a['post_return']=np.where(ok,np.expm1(post.sum(0)),np.nan)
  path=cum[-1]+np.cumsum(post,axis=0);hit=path>=0
  # Duration capped at 22 = right censored, zero if not below pre-event close at alarm.
  a['recovery_days']=np.where(ok,np.where(cum[-1]>=0,0,np.where(hit.any(0),hit.argmax(0)+1,22)),np.nan)
  a['recovered']=np.where(ok,(cum[-1]>=0)|hit.any(0),np.nan)
 return a
def hist_before(store,start,lo,metric):
 xs=[(v[0],v[1]) for v in store if lo<=v[0]<start and np.isfinite(v[1])]
 return (np.mean([v[1] for v in xs]),len(xs),max(v[0] for v in xs)) if len(xs)>=2 else (np.nan,len(xs),pd.NaT)
def build(root=ROOT):
 manifest=json.loads((root/'coord/inputs/manifest.json').read_text())
 sources={f'coord/inputs/{k}':v for k,v in manifest.items()}
 sources.update({'coord/results/events.csv':'c0993e431310e5ddf6b94faaebc723d8efebf56425d21893a754917289e45d76','coord/results/event_ledger.parquet':'f752ade303e9a63810a497b82d523e5423100fd98fc9d2ed8a7121f887dce3c7'})
 for k,v in sources.items():assert sha(root/k)==v,k
 E=pd.read_csv(root/'coord/results/events.csv',parse_dates=['start','end']);E=E[E.window==21].sort_values(['end','event_id'])
 L=pd.read_parquet(root/'coord/results/event_ledger.parquet',columns=['event_id','ticker','prior_complete','event_correlation','stock_log_return','peer_log_return','loo_breadth_mag_pass']);L=L[L.event_id.isin(E.event_id)]
 R=pd.read_parquet(root/'coord/inputs/sp500_returns.parquet'); D=R.index; ix={k:i for i,k in enumerate(R.columns)}; A=np.log1p(R.to_numpy());del R
 M=pd.read_parquet(root/'coord/inputs/membership.parquet')
 # Membership is as of start. Keep exited stocks' outcomes where available, never require end membership.
 out=[];err=[];eventrows=[]
 for e in E.itertuples():
  f=L[L.event_id==e.event_id].sort_values('ticker').copy(); names=f.ticker.to_numpy(); idx=[ix[k] for k in names]
  s=D.get_loc(e.start);t=D.get_loc(e.end);assert t-s==20
  x=A[s:t+1,idx];fixed=f.prior_complete.to_numpy()&np.isfinite(x).all(0);y=divide(np.sum(x[:,fixed],axis=1)[:,None]-np.where(fixed,x,0),fixed.sum()-fixed);assert fixed.sum()==e.detector_n
  z=response(x,y,e.direction,A[t+1:t+22,idx]);valid=np.isfinite(z['corr'])&f.event_correlation.notna()
  if valid.any():err.append(np.max(abs(z['corr'][valid]-f.event_correlation.to_numpy()[valid])))
  active=set(M.loc[(M.start<=e.start)&(M.end.isna()|(M.end>e.start)),'ticker'])
  f['member_at_start']=f.ticker.isin(active)
  f['scope']=e.scope;f['group']=e.group;f['direction']=e.direction;f['start']=e.start;f['end']=e.end;f['year']=e.year;f['post_available']=D[t+21] if t+21<len(D) else pd.NaT
  for k,v in z.items():f[k]=v
  # Disturbance-independent baseline: current formation roster, trailing data strictly before start.
  # Full roster may include recent entrants known at formation; 90% coverage enforced daily.
  h=A[max(0,s-max(WINDOWS)):s,idx];p=peers(h)
  for w in WINDOWS:
   if len(h)<w:continue
   b=stats(h[-w:],p[-w:],min_n=int(np.ceil(.9*w)))
   for k,v in b.items():f[f'base{w}_{k}']=v
  for sign,label in [(-1,'down'),(1,'up')]:
   f['conditional_'+label]=stats(h[-252:],p[-252:],sign*p[-252:]>0,min_n=40)['beta']
  # Remove completed broad event dates only, as known before this start; ordinary days not pure exogenous quiet states.
  ds=D[s-252:s]; quiet=np.ones(len(ds),bool)
  for q in E[(E.scope=='market')&(E.end<e.start)&(E.end>=ds[0])].itertuples():quiet&=~((ds>=q.start)&(ds<=q.end))
  for k,v in stats(h[-252:],p[-252:],quiet[:,None],min_n=100).items():f['quiet_'+k]=v
  prev=response(h[-21:],p[-21:],e.direction)
  for k in ['exposure','lag_beta','peak_time','drawdown']:f['base21_'+k]=prev[k]
  # Market stimulus characteristics: duration fixed; no future-dependent extension.
  g=np.mean(x[:,fixed],axis=1);c=np.r_[0.,np.cumsum(g)]
  eventrows.append(dict(event_id=e.event_id,scope=e.scope,group=e.group,direction=e.direction,start=e.start,end=e.end,year=e.year,breadth=e.breadth,pairwise_corr=e.pairwise_corr,n=e.detector_n,market_log_return=g.sum(),market_daily_vol=g.std(ddof=1)*np.sqrt(252),peak_day=int(np.argmax(e.direction*c)),onset_share=float(g[:5].sum()/g.sum()),post_available=f.post_available.iloc[0]))
  out.append(f.drop(columns=['prior_complete']))
  if len(out)%300==0:print('fingerprints',len(out),flush=True)
 q=pd.concat(out,ignore_index=True);assert max(err)<1e-6,max(err)
 q.to_parquet(O/'fingerprints.parquet',index=False,compression='zstd');pd.DataFrame(eventrows).to_csv(O/'stimuli.csv',index=False)
 print('fingerprints',len(q),'max correlation reconstruction error',max(err),flush=True)
 json.dump(dict(sources=sources,reconstruction_max_error=float(max(err)),rows=len(q),events=len(E),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,pyarrow=pyarrow.__version__)),open(O/'audit.json','w'),indent=2)
 return q
def ic(x,y):
 if len(x)<10:return np.nan
 a=rankdata(x);b=rankdata(y)
 if np.std(a)==0 or np.std(b)==0:return np.nan
 return np.corrcoef(a,b)[0,1]
def history(q):
 # Vectorized chronological range queries; labels strictly before start, including delayed recovery.
 F=q[q.member_at_start].reset_index(drop=True).copy();N=len(F)
 starts=F.start.to_numpy(dtype='datetime64[ns]').astype('int64')
 ends=F.end.to_numpy(dtype='datetime64[ns]').astype('int64')
 post=F.post_available.to_numpy(dtype='datetime64[ns]').astype('int64')
 years=(1,3,5,10);lower={w:(F.start-pd.DateOffset(years=w)).to_numpy(dtype='datetime64[ns]').astype('int64') for w in years}
 values={k:F[k].to_numpy(dtype=float) for k in METRICS}
 groups=F.groupby(['scope','direction','ticker'],sort=False).indices
 cols={}
 for k in METRICS:
  for w in years:
   cols[f'h{w}_{k}']=np.full(N,np.nan);cols[f'n{w}_{k}']=np.zeros(N,dtype=np.int32)
  cols[f'last_{k}']=np.full(N,np.datetime64('NaT'),dtype='datetime64[ns]')
 for k in ['beta','exposure']:
  cols[f'opposite5_{k}']=np.full(N,np.nan);cols[f'opposite5_n_{k}']=np.zeros(N,dtype=np.int32)
 def query(ids,source,k,opposite=False):
  ready=post if k in ['post_return','recovery_days'] else ends
  src=source[np.isfinite(values[k][source])&(ready[source]!=np.iinfo(np.int64).min)]
  order=np.argsort(ready[src],kind='stable');src=src[order];d=ready[src];v=values[k][src]
  total=np.r_[0.,np.cumsum(v)];hi=np.searchsorted(d,starts[ids],side='left')
  for w in ([5] if opposite else years):
   lo=np.searchsorted(d,lower[w][ids],side='left');cnt=hi-lo
   mu=np.full(len(ids),np.nan);ok=cnt>=2;mu[ok]=(total[hi[ok]]-total[lo[ok]])/cnt[ok]
   if opposite:
    cols[f'opposite5_{k}'][ids]=mu;cols[f'opposite5_n_{k}'][ids]=cnt
   else:
    cols[f'h{w}_{k}'][ids]=mu;cols[f'n{w}_{k}'][ids]=cnt
    if w==5:
     cols[f'last_{k}'][ids[ok]]=d[hi[ok]-1].astype('datetime64[ns]')
     assert (d[hi[ok]-1]<starts[ids[ok]]).all()
 for key,ids in groups.items():
  for k in METRICS:query(ids,ids,k)
  other=groups.get((key[0],-key[1],key[2]))
  if other is not None:
   for k in ['beta','exposure']:query(ids,other,k,True)
 F=pd.concat([F,pd.DataFrame(cols)],axis=1)
 # Independent direct chronological check of every metric on 100 random rows.
 for i in np.random.default_rng(731).choice(N,min(N,100),replace=False):
  r=F.iloc[i];ids=groups[(r.scope,r.direction,r.ticker)]
  for k in METRICS:
   ready='post_available' if k in ['post_return','recovery_days'] else 'end'
   seq=list(zip(F.loc[ids,ready],F.loc[ids,k]))
   for w in years:
    v,c,last=hist_before(seq,r.start,r.start-pd.DateOffset(years=w),k)
    assert c==r[f'n{w}_{k}'] and np.isclose(v,r[f'h{w}_{k}'],equal_nan=True,atol=1e-10),(i,k,w)
 F.to_parquet(O/'causal_fingerprints.parquet',index=False,compression='zstd')
 print('Causal fingerprints',len(F), 'direct history cross-check: 100 rows x 9 metrics x 4 horizons',flush=True)
 return F
def main():
 q=build();history(q)
if __name__=='__main__':main()

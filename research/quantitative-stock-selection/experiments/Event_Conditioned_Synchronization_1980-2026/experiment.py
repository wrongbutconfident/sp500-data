"""Offline event-conditioned synchronization resistance; frozen prior-study panels."""
from pathlib import Path
import hashlib,json,itertools,platform
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn import __version__ as sklearn_version
import scipy,pyarrow
ROOT=Path(__file__).resolve().parent; I=ROOT/'inputs';O=ROOT/'results';O.mkdir(exist_ok=True)
WINDOWS=(5,21,63); PRIMARY=21
BREADTH=.75; MAG=.75; CORR=.20; COVER=.90; MIN_GROUP=20
METHODS=['history','residual_history','beta','conditional_beta','volatility','correlation','random','history_beta']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
 for n,h in json.loads((I/'manifest.json').read_text()).items():
  if sha(I/n)!=h:raise ValueError(n)
 r=pd.read_parquet(I/'sp500_returns.parquet').sort_index(axis=1);m=pd.read_parquet(I/'membership.parquet')
 assert r.index.is_unique and r.columns.is_unique
 return r,m
def prior_roster(m,d):
 return set(m.loc[(m.start<=d)&(m.end.isna()|(m.end>d)),'ticker'])
def train(h):
 # Complete prior history only, fixed before first return of year. Missing names stay in audit.
 sd=np.std(h,axis=0,ddof=1);ok=np.isfinite(h).all(0)&(sd>1e-10)
 return ok,sd
def groups(h,names):
 ok,sd=train(h); z=h[:,ok];z=(z-z.mean(0))/sd[ok]
 labels=KMeans(n_clusters=8,n_init=10,random_state=731).fit_predict(z.T)
 return {'market':np.arange(len(names)),**{f'cluster_{k}':np.flatnonzero(ok)[labels==k] for k in range(8) if sum(labels==k)>=MIN_GROUP}}
def avg_corr(x):
 sd=x.std(0,ddof=1);v=x[:,sd>1e-10];sd=sd[sd>1e-10]
 if v.shape[1]<2:return np.nan
 z=(v-v.mean(0))/sd;n=z.shape[1]
 return (np.sum(z.sum(1)**2)/(len(x)-1)-n)/(n*(n-1))
def trigger_windows(x,sd,w):
 # x contains ordered daily log returns; rolling sum includes current close only.
 # Nonoverlap of event windows within scope/horizon. Causal greedy earliest qualifying close.
 sums=pd.DataFrame(x).rolling(w,min_periods=w).sum().to_numpy()
 last=-1
 for end in range(w-1,len(x)):
  start=end-w+1
  if start<=last:continue
  v=sums[end];valid=np.isfinite(v)&np.isfinite(sd)&(sd>1e-10)
  if valid.sum()<max(MIN_GROUP,int(np.ceil(COVER*len(v)))):continue
  z=v[valid]/(sd[valid]*np.sqrt(w)); pos=(z>0).mean();neg=(z<0).mean()
  direction=1 if pos>=neg else -1; breadth=max(pos,neg); mag=direction*np.median(z)
  if breadth<BREADTH or mag<MAG:continue
  c=avg_corr(x[start:end+1,valid])
  if not np.isfinite(c) or c<CORR:continue
  last=end
  yield start,end,direction,breadth,mag,c,v,valid
def fit(h):
 # Exact leave-one-out daily mean, using observed group members, require 90% group coverage.
 valid=np.isfinite(h);n=valid.sum(1);s=np.nansum(h,axis=1)
 with np.errstate(invalid='ignore',divide='ignore'):
  peer=(s[:,None]-np.where(valid,h,0))/(n[:,None]-valid)
  peer[(n[:,None]-valid)<np.ceil(COVER*(h.shape[1]-1))]=np.nan
  def regression(mask):
   good=valid&np.isfinite(peer)&mask;N=good.sum(0)
   a=np.where(good,h,0);b=np.where(good,peer,0)
   mx=a.sum(0)/N;my=b.sum(0)/N
   xx=np.where(good,h-mx,0);yy=np.where(good,peer-my,0)
   cov=(xx*yy).sum(0);var=(yy**2).sum(0);vx=(xx**2).sum(0)
   beta=cov/var;alpha=mx-beta*my;corr=cov/np.sqrt(var*vx)
   ok=(N>=40)&(var>0)&(vx>0)
   return np.where(ok,beta,np.nan),np.where(ok,alpha,np.nan),np.where(ok,corr,np.nan)
  beta,alpha,corr=regression(np.ones_like(valid))
  down,_,_=regression(peer<0);up,_,_=regression(peer>0)
 return beta,alpha,corr,down,up
def spearman(x,y):
 good=np.isfinite(x)&np.isfinite(y);x=np.asarray(x)[good];y=np.asarray(y)[good]
 if len(x)<10:return np.nan
 a=rankdata(x);b=rankdata(y)
 if np.std(a)==0 or np.std(b)==0:return np.nan
 return np.corrcoef(a,b)[0,1]
def scores_for_event(df):
 # Historical features are calculated from only earlier completed, same sign and horizon/ scope events.
 # A 5-year trailing calendar duration; minimum three labels; membership of previous groups may differ.
 hist={};rows=[];sel=[]
 for eid,g in df.groupby('event_id',sort=False):
  g=g.copy(); first=g.iloc[0];start=first.start;end=first.end
  hv=[];rv=[];counts=[]
  lower=start-pd.DateOffset(years=5)
  for t in g.ticker:
   key=(first.scope,first.window,first.direction,t)
   old=[v for v in hist.get(key,[]) if v[0]<start and v[0]>=lower]
   counts.append(len(old))
   hv.append(np.mean([v[1] for v in old]) if len(old)>=3 else np.nan)
   residuals=[v[2] for v in old if np.isfinite(v[2])]
   rv.append(np.mean(residuals) if len(residuals)>=3 else np.nan)
  g['history']=hv;g['residual_history']=rv;g['history_n']=counts
  # Combined predictor uses equal rank weights, no tuning.
  for c in ['history','residual_history']:
   if c not in g:g[c]=np.nan
  common=g[['history','residual_history','beta','conditional_beta','volatility','correlation']].notna().all(axis=1)
  # Primary common cohort determined BEFORE outcomes. Rankings use same cohort for all methods.
  g['history_beta']=np.nan
  g.loc[common,'history_beta']=(g.loc[common,'history'].rank(pct=True)+g.loc[common,'beta'].rank(pct=True))/2
  g['random']=np.random.default_rng(1000+start.toordinal()+int(first.window)+int(first.direction)).random(len(g))
  g['common']=common
  eligible=g.loc[common].copy();N=len(eligible);observed=eligible.resistance.notna()
  for method in METHODS:
   if N<10:continue
   pick=eligible.sort_values([method,'ticker'],ascending=[False,True]).head(max(1,int(np.ceil(.1*N))))
   v=eligible.loc[observed]
   loo=v[v.loo_breadth_mag_pass]
   rows.append(dict(event_id=eid,scope=first.scope,group=first.group,window=first.window,direction=first.direction,start=start,end=end,year=end.year,method=method,n_scored=N,n_observed=len(v),ic=spearman(v[method],v.resistance),residual_ic=spearman(v[method],v.residual_resistance),loo_ic=spearman(loo[method],loo.resistance),top_n=len(pick),top_observed=pick.resistance.notna().sum(),top_resistance=pick.resistance.mean(),top_return=pick.stock_log_return.mean(),all_return=v.stock_log_return.mean(),top_residual=pick.residual_resistance.mean()))
   for t in pick.ticker:sel.append((eid,method,t))
  # Only after scoring update histories. Caller sorts by alarm date; explicit end < start blocks overlap.
  for r in g.itertuples():
   if np.isfinite(r.resistance):
    key=(r.scope,r.window,r.direction,r.ticker);hist.setdefault(key,[]).append((end,r.resistance,r.residual_resistance))
  yield g,rows,sel
def main():
 r,m=load();dates=r.index;events=[];ledgers=[];assign=[];coverage=[];eid=0
 for year in range(1980,2027):
  ids=np.flatnonzero(dates.year==year)
  if len(ids)==0 or ids[0]<252:continue
  orig=dates[ids[0]-1];names=sorted(prior_roster(m,orig)&set(r.columns))
  h=np.log1p(r.loc[:,names].iloc[ids[0]-252:ids[0]].to_numpy(dtype=float))
  x=np.log1p(r.loc[:,names].iloc[ids].to_numpy(dtype=float));ok,sd=train(h)
  gs=groups(h,names)
  coverage.append(dict(year=year,origin=orig,roster=len(names),complete_prior=int(ok.sum()),clustered=sum(len(v) for k,v in gs.items() if k!='market'),groups=len(gs)-1))
  for group,j in gs.items():
   scope='market' if group=='market' else 'subset';nn=np.array(names)[j];xx=x[:,j];hh=h[:,j];s=sd[j];s=np.where(ok[j],s,np.nan)
   beta,alpha,corr,down,up=fit(hh)
   for t in nn:assign.append((year,orig,scope,group,t))
   for w in WINDOWS:
    for start,end,direction,br,mag,c,v,valid in trigger_windows(xx,s,w):
     d0,d1=dates[ids[start]],dates[ids[end]];n=valid.sum()
     # Target endpoint is complete return even for untrained stock; peer set fixed at event evaluation.
     obs=np.isfinite(v);total=np.sum(v[valid]);den=n-valid
     peer=(total-np.where(valid,v,0))/den
     resistance=-direction*(v-peer)/np.maximum(abs(peer),1e-8)
     residual=-direction*(v-alpha*w-beta*peer)/np.maximum(abs(peer),1e-8)
     # Exact leave-one-out breadth/magnitude gate; corr gate remains full group (see limitations).
     z=v[valid]/(s[valid]*np.sqrt(w));loo=np.ones(len(nn),bool)
     for pos in np.flatnonzero(valid):
      zz=np.delete(z,np.searchsorted(np.flatnonzero(valid),pos))
      loo[pos]=len(zz)>=MIN_GROUP and (direction*zz>0).mean()>=BREADTH and direction*np.median(zz)>=MAG
     block=xx[start:end+1];daily_peer=(np.sum(block[:,valid],axis=1)[:,None]-np.where(valid,block,0))/den
     a=block-block.mean(0);b=daily_peer-daily_peer.mean(0)
     with np.errstate(divide='ignore',invalid='ignore'):
      event_corr=np.sum(a*b,axis=0)/np.sqrt(np.sum(a*a,axis=0)*np.sum(b*b,axis=0))
     events.append(dict(event_id=eid,scope=scope,group=group,window=w,year=year,start=d0,end=d1,signal_date=orig,direction=direction,breadth=br,median_standardized=mag,pairwise_corr=c,group_n=len(nn),complete_event_n=int(obs.sum()),detector_n=int(n),market_log_return=float(np.mean(v[valid]))))
     ledgers.append(pd.DataFrame(dict(event_id=eid,scope=scope,group=group,window=w,start=d0,end=d1,direction=direction,ticker=nn,stock_log_return=v,peer_log_return=peer,resistance=resistance,residual_resistance=residual,event_correlation=event_corr,loo_breadth_mag_pass=loo,beta=-beta,conditional_beta=-(down if direction<0 else up),volatility=-s,correlation=-corr,prior_complete=ok[j])))
     eid+=1
  print(year,len(events),flush=True)
 E=pd.DataFrame(events);E.to_csv(O/'events.csv',index=False)
 pd.DataFrame(assign,columns=['year','formation_date','scope','group','ticker']).to_parquet(O/'group_assignments.parquet',index=False)
 pd.DataFrame(coverage).to_csv(O/'annual_coverage.csv',index=False)
 # Event history chrono sort; same-close events disjoint within same scope/horizon for a given ticker.
 L=pd.concat(ledgers,ignore_index=True).sort_values(['end','event_id','ticker']).reset_index(drop=True)
 out=[]
 for g,rows,sel in scores_for_event(L):out.append(g)
 L=pd.concat(out,ignore_index=True);L.to_parquet(O/'event_ledger.parquet',index=False,compression='zstd')
 pd.DataFrame(rows).to_csv(O/'prediction_events.csv',index=False)
 pd.DataFrame(sel,columns=['event_id','method','ticker']).to_parquet(O/'selections.parquet',index=False)
 json.dump(dict(windows=WINDOWS,primary=PRIMARY,breadth=BREADTH,mag=MAG,corr=CORR,coverage=COVER,min_group=MIN_GROUP,seed=731,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn_version,pyarrow=pyarrow.__version__,ledger_rows=len(L),events=len(E)),open(O/'audit.json','w'),indent=2)
if __name__=='__main__': main()

import argparse,ctypes as ct,json,hashlib,subprocess
from pathlib import Path
import numpy as np,pandas as pd,pyarrow
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def main(root):
 o=HERE/'results';o.mkdir(exist_ok=True);inp=HERE/'inputs'
 old=json.loads((inp/'old_manifest.json').read_text());new=json.loads((inp/'new_manifest.json').read_text())
 for f,h in new['prior_source_hashes'].items():assert sha(root/f)==h,(f,sha(root/f))
 for f in ['world_prices.parquet','world_returns.parquet','candidates.csv','CALM.json','benchmark_returns.parquet']:assert sha(root/'adversity'/f)==new['frozen_inputs'][f]
 for f in ['calendar_rf.csv','cap_weighted_total_return.csv']:assert sha(inp/f)==old['prior_inputs'][f]
 cal=pd.read_csv(inp/'calendar_rf.csv',parse_dates=['dt']);dates=pd.DatetimeIndex(cal.dt);first=dates.searchsorted('1981-01-01');dd=dates[first:];years=dd.year.to_numpy();rf=cal.rf.to_numpy()[first:]
 assert np.isfinite(rf).all()
 mem=pd.read_parquet(root/'membership_intervals.parquet');sp=sorted(mem.ticker.unique());world=pd.read_csv(root/'adversity/candidates.csv').Symbol.tolist()+['CALM'];names=np.array(sorted(set(sp)|set(world)));N=len(names);ix={t:i for i,t in enumerate(names)}
 wmask=np.isin(names,world);smask=np.isin(names,sp)
 q=pd.read_parquet(root/'prices.parquet',columns=['ticker','date','adj_close','source'],filters=[('ticker','in',sp)])
 no=pd.read_csv(root/'no_trade_days.csv',parse_dates=['date']);q=q.merge(no[['ticker','date']].drop_duplicates().assign(flag=True),on=['ticker','date'],how='left')
 q=q[q.flag.isna()&q.adj_close.gt(0)&np.isfinite(q.adj_close)&q.source.ne('carried-patch')&q.date.isin(dates)]
 assert not q.duplicated(['date','ticker']).any()
 px=q.pivot(index='date',columns='ticker',values='adj_close').reindex(index=dates,columns=names).to_numpy(copy=True);del q,no
 active=np.zeros(px.shape,dtype=np.uint8)
 for z in mem.itertuples():
  lo=dates.searchsorted(z.start);hi=len(dates) if pd.isna(z.end) else dates.searchsorted(z.end);active[lo:hi,ix[z.ticker]]=1
 wp=pd.read_parquet(root/'adversity/world_prices.parquet');j=json.loads((root/'adversity/CALM.json').read_bytes())['chart']['result'][0];assert j['meta']['symbol']=='CALM' and j['meta']['currency']=='USD'
 dt=pd.to_datetime(j['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None)
 s=pd.Series(j['indicators']['adjclose'][0]['adjclose'],index=dt,dtype=float);v=pd.Series(j['indicators']['quote'][0]['volume'],index=dt,dtype=float);wp['CALM']=s.where(v.gt(0)&s.gt(0)&np.isfinite(s))
 wpx=wp.reindex(dates)[names[wmask]].to_numpy()
 # World provider exclusively for the 89 tickers in matched runs. No joining price levels across vendors.
 def returns_and_factors(p):
  r=np.full_like(p,np.nan);r[1:]=p[1:]/p[:-1]-1
  good=np.isfinite(p).astype(np.uint8);fac=np.ones_like(p);last=np.full(p.shape[1],np.nan)
  for d in range(len(p)):
   valid=good[d].astype(bool);obs=valid&np.isfinite(last);fac[d,obs]=p[d,obs]/last[obs];last[valid]=p[d,valid]
  return r,np.ascontiguousarray(good),np.ascontiguousarray(fac)
 subprocess.run(['g++','-O3','-shared','-fPIC',str(HERE/'engine.cpp'),'-o',str(HERE/'engine.so')],check=True)
 lib=ct.CDLL(str(HERE/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS');lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.step.argtypes=[ct.c_void_p,ct.c_int,dp,ip,bp,dp,bp,bp,bp,ct.c_int,ip,dp,ip,ip,dp,ip];lib.step.restype=None
 freq=np.array([32],np.int32);th=np.array([0.]);pers=np.array([1],np.int32);ctl=np.array([1],np.int32);buf=np.zeros((1,20));support=np.empty((1,50),np.int32)
 starts=np.r_[True,dates.year[1:]!=dates.year[:-1]];starts[:first]=False
 paths={};hold=[];elig=[];exitlog=[];events=[];origin={}
 for model in ['SP500','SP500_matched','World89','Union']:
  print('model',model,flush=True)
  if model=='SP500':p=px;A=active
  else:
   p=px.copy();p[:,wmask]=wpx
   if model=='SP500_matched':A=active
   elif model=='Union':A=active.copy();A[:,wmask]=1
   else:A=np.broadcast_to(wmask.astype(np.uint8),active.shape).copy()
  ret,good,fac=returns_and_factors(p)
  path=np.zeros((len(dd),20));path[:,0]=1;path[:,4]=1;ctx=lib.create(N,1);live=False;prevS=set();Q=None;start_year=None
  for d in range(first,len(dates)):
   if starts[d]:
    lo=dates.searchsorted(pd.Timestamp(year=dates[d].year-2,month=1,day=1));ids=np.flatnonzero(A[d]).astype(np.int32);raw=ret[lo:d][:,ids];ok=np.isfinite(raw).all(0)&(np.nan_to_num(raw).std(0)>1e-7);eligible=ids[ok]
    elig.append((model,dates[d],len(ids),len(eligible),sum(wmask[eligible]),sum(active[d,eligible]==0)))
    if not live and len(eligible)<50:continue
    assert len(eligible)>=50,(model,dates[d],len(eligible))
    if not live:live=True;start_year=dates[d].year
    z=ret[lo:d][:,eligible];Q=np.ascontiguousarray(np.cov(z,rowvar=False)*252);ids=eligible;ok=np.ones(len(ids),np.uint8);qdate=dates[d]
   if not live:continue
   # Annual only: no fresh support call on other dates; pass last valid covariance, membership independently current.
   lib.step(ctx,len(ids),Q,ids,ok,fac[d],good[d],good[d-1],A[d],32 if starts[d] else 0,freq,th,pers,ctl,buf,support);path[d-first]=buf[0]
   S=set(support[0][support[0]>=0]);assert len(S)==int(buf[0,19]) and all(A[d,list(S)])
   if starts[d]:
    assert len(S)==50 and S.issubset(set(ids))
    loc=np.searchsorted(ids,sorted(S));qq=Q[np.ix_(loc,loc)];portvar=qq.mean()
    for k,cov in zip(sorted(S),qq.mean(1)):
     hold.append((model,dates[d],names[k],bool(wmask[k]),bool(active[d,k]),.02,np.sqrt(Q[np.searchsorted(ids,k),np.searchsorted(ids,k)]),cov,.02*cov/portvar,np.sqrt(portvar)))
   if not starts[d] and prevS!=S:
    for k in prevS-S:exitlog.append((model,dates[d],names[k],bool(good[d,k]),bool(active[d,k])))
   if S!=prevS:events.append((model,dates[d],';'.join(names[sorted(S)])))
   prevS=S
  lib.destroy(ctx);paths[model]=path;origin[model]=start_year
  del ret,good,fac
  if model!='SP500':del p
  print(model,'start',start_year,'done',flush=True)
 h=pd.DataFrame(hold,columns=['model','date','ticker','world89','sp_member','weight','individual_vol','cov_with_portfolio','variance_share','estimated_portfolio_vol']);h.to_csv(o/'annual_holdings.csv',index=False);pd.DataFrame(elig,columns=['model','date','universe_size','eligible','world_eligible','nonmember_eligible']).to_csv(o/'eligibility.csv',index=False)
 pd.DataFrame(exitlog,columns=['model','date','ticker','execution_quote','sp_member']).to_csv(o/'target_removals.csv',index=False);pd.DataFrame(events,columns=['model','date','tickers']).to_csv(o/'target_events.csv',index=False)
 fields=['gross_factor','exit_turn','trade_turn','holdings','cash','stale','assessment','reset','missing','frozen','forced_exit','exit_no_quote','swaps','fills','eligibility_kicks','persistence_pending','threshold_rejected','predicted_relative_variance_reduction','swap_cap_hit','selected_count']
 np.savez_compressed(o/'daily_paths.npz',dates=dd.to_numpy(),fields=fields,**paths)
 # Benchmarks from verified same snapshot: exact daily cap total returns available from 1988-01-05; annual cap original series available earlier.
 b=pd.read_parquet(root/'adversity/benchmark_returns.parquet').reindex(dd)
 capannual=pd.read_csv(inp/'cap_weighted_total_return.csv').set_index('year').annual_return
 periods=[('full',1981,2025),('common',max(origin.values()),2025),('cap_daily_common',max(1989,max(origin.values())),2025),('2026_YTD',2026,2026),('1981-1994',1981,1994),('1995-2009',1995,2009),('2010-2025',2010,2025)]+[(f'{y}s',max(1981,y),min(2025,y+9)) for y in range(1980,2030,10)]
 summaries=[];annual=[];daily=pd.DataFrame(index=dd)
 def metrics(name,cost,x,turn,path,st):
  daily[f'{name}_{cost}']=x
  for y in range(1981,2027):
   m=years==y;z=x[m];annual.append((name,cost,y,np.prod(1+z)-1 if np.isfinite(z).all() else np.nan,float(turn[m].sum()/2),float(path[m,3].mean()) if path is not None else np.nan))
  for tag,lo,hi in periods:
   m=(years>=lo)&(years<=hi);z=x[m];rf1=rf[m];ny=hi-lo+1
   if not len(z) or not np.isfinite(z).all():continue
   ex=z-rf1;wealth=np.cumprod(np.r_[1.,1+z]);down=np.sqrt(np.mean(np.minimum(ex,0)**2))
   summaries.append(dict(model=name,cost_bps=cost,period=tag,start=lo,end=hi,years=ny,total_return=wealth[-1]-1,cagr=wealth[-1]**(1/ny)-1 if hi<2026 else np.nan,vol=z.std(ddof=1)*np.sqrt(252),sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),sortino=ex.mean()/down*np.sqrt(252) if down else np.nan,drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),oneway_turnover=turn[m].sum()/2/ny if path is not None else np.nan,mean_holdings=path[m,3].mean() if path is not None else np.nan,min_holdings=path[m,3].min() if path is not None else np.nan,resets=path[m,7].sum() if path is not None else np.nan,forced_exits=path[m,10].sum() if path is not None else np.nan,unquoted_exits=path[m,11].sum() if path is not None else np.nan,cash=path[m,4].mean() if path is not None else np.nan))
 for name,p in paths.items():
  for c in [0,1,5,10,25,50]:
   x=p[:,0]*(1-c/10000*p[:,1])*(1-c/10000*p[:,2])-1;metrics(name,c,x,p[:,1]+p[:,2],p,origin[name])
 for name,col in [('Cap_daily','cap'),('Equal_daily','equal')]:metrics(name,0,b[col].to_numpy(),np.zeros(len(dd)),None,1981)
 for tag,lo,hi in periods:
  if hi>=2026:continue
  z=capannual.reindex(range(lo,hi+1))
  if z.notna().all():summaries.append(dict(model='Cap_annual',cost_bps=0,period=tag,start=lo,end=hi,years=hi-lo+1,total_return=np.prod(1+z)-1,cagr=np.prod(1+z)**(1/(hi-lo+1))-1))
 pd.DataFrame(summaries).to_csv(o/'summary.csv',index=False);pd.DataFrame(annual,columns=['model','cost_bps','year','return','oneway_turnover','mean_holdings']).to_csv(o/'annual.csv',index=False);daily.to_csv(o/'daily_returns.csv.gz',compression='gzip')
 # Additional stocks frequency among annual signals and risk-share when selected, including pre-membership years.
 h['nonmember']=~h.sp_member;h['nonmember_variance_share']=h.variance_share*h.nonmember
 f=h.groupby(['model','ticker']).agg(selected_years=('date','size'),nonmember_years=('nonmember','sum'),mean_variance_share=('variance_share','mean'),mean_cov_with_portfolio=('cov_with_portfolio','mean'),mean_nonmember_variance_share=('nonmember_variance_share','mean')).reset_index();f['frequency']=f.selected_years/f.model.map(h.groupby('model').date.nunique());f.to_csv(o/'selection_frequency.csv',index=False)
 h.groupby(['model','date']).agg(nonmember_count=('nonmember','sum'),nonmember_risk_share=('nonmember_variance_share','sum'),estimated_vol=('estimated_portfolio_vol','first')).to_csv(o/'nonmember_exposure.csv')
 print('start years',origin,flush=True)
 (o/'run_manifest.json').write_text(json.dumps({'origins':origin,'historical_price_hash':sha(root/'prices.parquet'),'old_price_hash':old['price_sha256'],'engine_hash':sha(HERE/'engine.cpp'),'start':str(dd[0]),'end':str(dd[-1]),'versions':{'numpy':np.__version__,'pandas':pd.__version__,'pyarrow':pyarrow.__version__}},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)

import argparse,pathlib,ctypes as ct,json,time
import numpy as np,pandas as pd
P=pathlib.Path
MODELS=[(1,3),(2,2),(2,5),(2,10),(5,5)]
COST=[0,1,5,10,25,50];PERIODS=[(1981,2025),(1981,1994),(1995,2009),(2010,2025),(1981,1989),(1990,1999),(2000,2009),(2010,2019),(2020,2025),(2026,2026)]
def specs():
 rows=[]
 for name,flag in [('D',1),('W',2),('M',4),('Q',8)]:
  for t in [0,.0025,.005,.01,.02,.05]:
   for p in [1,3]:rows.append((f'adaptive_{name}_{100*t:g}pct_p{p}',flag,t,p,0,name))
 for name,flag in [('M',4),('Q',8),('S',16),('A',32)]:rows.append((f'calendar_{name}',flag,0,1,1,name))
 return rows
def load_cache(p,key):return np.load(p/(key+'.npy'),mmap_mode='r')
class Window:
 def __init__(self,x,valid,lo,hi):
  self.x=x;self.valid=valid;self.lo=lo;self.hi=hi;z=x[lo:hi];self.s=z.sum(0);self.ss=z.T@z;self.count=valid[lo:hi].sum(0)
 def advance(self,lo,hi):
  assert lo>=self.lo and hi>=self.hi
  for k in range(self.lo,lo):
   z=self.x[k];self.s-=z;self.ss-=np.outer(z,z);self.count-=self.valid[k]
  for k in range(self.hi,hi):
   z=self.x[k];self.s+=z;self.ss+=np.outer(z,z);self.count+=self.valid[k]
  self.lo=lo;self.hi=hi
 def cov(self):
  n=self.hi-self.lo;return (self.ss-np.outer(self.s,self.s)/n)*252/(n-1),self.count==n
def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--inputs',required=True);p.add_argument('--out',required=True);p.add_argument('--vol',type=int,required=True);p.add_argument('--corr',type=int,required=True);a=p.parse_args();cache=P(a.cache);o=P(a.out);o.mkdir(exist_ok=True,parents=True);model=f'{a.vol}y/{a.corr}y';tag=f'{a.vol}y_{a.corr}y'
 dates=pd.DatetimeIndex(load_cache(cache,'dates'));r=load_cache(cache,'returns');good=load_cache(cache,'good');factor=load_cache(cache,'factor');active=load_cache(cache,'active');rf0=load_cache(cache,'rf');names=load_cache(cache,'tickers')
 N=r.shape[1];first=dates.searchsorted('1981-01-01');dd=dates[first:];D=len(dd);yy=dd.year.to_numpy();rf=rf0[first:];assert np.isfinite(rf).all()
 m=dates.to_period('M');week=dates.to_period('W-SUN');month_start=np.r_[True,m[1:]!=m[:-1]];week_start=np.r_[True,week[1:]!=week[:-1]]
 flags=np.ones(len(dates),np.int32);flags|=week_start.astype(np.int32)*2;flags|=month_start.astype(np.int32)*4;flags|=(month_start&((dates.month-1)%3==0)).astype(np.int32)*8;flags|=(month_start&((dates.month-1)%6==0)).astype(np.int32)*16;flags|=(month_start&(dates.month==1)).astype(np.int32)*32
 # First trading day uses month-start cutoff (same as frozen prior monthly signals); otherwise exact calendar-date lookback.
 base=pd.DatetimeIndex(np.where(month_start, m.start_time.to_numpy(),dates.to_numpy()));lookbacks={y:dates.searchsorted(base-pd.DateOffset(years=y)) for y in {a.vol,a.corr}}
 rules=specs();K=len(rules);labels=np.array([model+'|'+z[0] for z in rules]);freq=np.array([z[1] for z in rules],np.int32);th=np.array([z[2] for z in rules]);pers=np.array([z[3] for z in rules],np.int32);ctl=np.array([z[4] for z in rules],np.int32)
 lib=ct.CDLL(str(P(__file__).resolve().parent/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.step.argtypes=[ct.c_void_p,ct.c_int,dp,ip,bp,dp,bp,bp,bp,ct.c_int,ip,dp,ip,ip,dp,ip];lib.step.restype=None
 ctx=lib.create(N,K);out=np.empty((K,D,20));support=np.empty((K,50),np.int32);sup_month=[];sup_dates=[];events=[];prev=np.full((K,50),-1,np.int32);elig=[];starts=np.flatnonzero(month_start&(np.arange(len(dates))>=first));assert starts[0]==first
 for mi,start in enumerate(starts):
  end=starts[mi+1] if mi+1<len(starts) else len(dates)
  # Month union only used to size calculation; daily current membership masks candidates.
  ids=np.flatnonzero(active[start:end].any(0)).astype(np.int32);offset=min(lookbacks[y][start] for y in lookbacks);raw=r[offset:end][:,ids];valid=np.isfinite(raw);x=np.where(valid,raw,0.)
  windows={y:Window(x,valid,lookbacks[y][start]-offset,start-offset) for y in lookbacks}
  for d in range(start,end):
   cv={}
   for y,w in windows.items():
    w.advance(lookbacks[y][d]-offset,d-offset);cv[y]=w.cov()
   V,okv=cv[a.vol];C,okc=cv[a.corr];vv=V.diagonal();cc=C.diagonal();ok=okv&okc&(vv>1e-14)&(cc>1e-14)&(active[d,ids]>0)
   assert ok.sum()>=50,(model,dates[d],ok.sum())
   if a.vol==a.corr:Q=V
   else:
    scale=np.sqrt(np.maximum(vv,0)/np.maximum(cc,1e-14));Q=C*scale[:,None]*scale[None,:]
   buf=np.empty((K,20));lib.step(ctx,len(ids),np.ascontiguousarray(Q),ids,np.ascontiguousarray(ok,np.uint8),factor[d],good[d],good[d-1],active[d],int(flags[d]),freq,th,pers,ctl,buf,support);out[:,d-first]=buf
   # Store exact target transitions (sorted canonical ids). Membership and eligible audits.
   ss=np.sort(support,axis=1);changed=np.flatnonzero(np.any(ss!=prev,axis=1))
   for j in changed:events.append((d-first,int(j),ss[j].copy()))
   prev=ss
   if month_start[d]:
    sup_month.append(ss.copy());sup_dates.append(str(dates[d].date()));elig.append((str(dates[d].date()),int(ok.sum()),int(active[d].sum())))
  if mi%60==0:print(tag,dates[start].date(),'processed',flush=True)
 lib.destroy(ctx);assert np.isfinite(out).all() and (out[:,:,0]>0).all() and (out[:,:,4]>=0).all()
 np.savez_compressed(o/(tag+'_paths.npz'),paths=out[:,:,:20],dates=dd.strftime('%Y-%m-%d').to_numpy(dtype='U10'),strategies=labels,fields=np.array(['gross_factor','exit_turn','trade_turn','holdings','cash','stale','assessment','reset','missing','frozen','forced_exit','exit_no_quote','swaps','fills','eligibility_kicks','persistence_pending','threshold_rejected','predicted_relative_variance_reduction','swap_cap_hit','selected_count']))
 np.savez_compressed(o/(tag+'_support.npz'),dates=dd.strftime('%Y-%m-%d').to_numpy(dtype='U10'),strategies=labels,tickers=names,event_day=np.array([e[0] for e in events],np.int32),event_strategy=np.array([e[1] for e in events],np.int16),target_ids=np.array([e[2] for e in events],np.int32),monthly_dates=np.array(sup_dates),monthly_support=np.array(sup_month))
 pd.DataFrame(elig,columns=['date','eligible','members']).to_csv(o/(tag+'_eligibility.csv'),index=False)
 summary=[];ann=[];cap=pd.read_csv(P(a.inputs)/'cap_weighted_total_return.csv').set_index('year').annual_return;ym={y:yy==y for y in range(1981,2027)};masks={(lo,hi):(yy>=lo)&(yy<=hi) for lo,hi in PERIODS}
 for j,label in enumerate(labels):
  q=out[j];turn=q[:,1]+q[:,2];name,flag,t,p,control,freqname=rules[j]
  for bps in COST:
   net=q[:,0]*(1-bps/10000*q[:,1])*(1-bps/10000*q[:,2])-1;ar={y:np.prod(1+net[mask])-1 for y,mask in ym.items()}
   for y,mask in ym.items():
    x=q[mask];ann.append((label,bps,y,ar[y],turn[mask].sum()/2,int(x[:,12].sum()),int(x[:,13].sum()),int(x[:,7].sum()),int(x[:,6].sum())))
   for (lo,hi),mask in masks.items():
    x=net[mask];ex=x-rf[mask];wealth=np.cumprod(np.r_[1.,1+x]);yr=np.array([ar[y] for y in range(lo,hi+1)]);ny=hi-lo+1;z=q[mask]
    summary.append(dict(strategy=label,model=model,rule=name,assessment=freqname,threshold=t,persistence=p,control=bool(control),cost_bps=bps,period=f'{lo}-{hi}',years=ny,total_return=wealth[-1]-1,cagr=wealth[-1]**(1/ny)-1 if hi!=2026 else np.nan,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),worst_year=yr.min(),mean_annual_oneway_turnover=turn[mask].sum()/(2*ny),mean_holdings=z[:,3].mean(),min_holdings=z[:,3].min(),mean_cash_weight=z[:,4].mean(),max_stale_weight=z[:,5].max(),assessment_events=int(z[:,6].sum()),reset_events=int(z[:,7].sum()),discretionary_swaps=int(z[:,12].sum()),mandatory_fills=int(z[:,13].sum()),eligibility_kicks=int(z[:,14].sum()),persistence_pending=int(z[:,15].sum()),threshold_rejected=int(z[:,16].sum()),mean_predicted_gain_on_swap=z[z[:,17]>0,17].mean() if (z[:,17]>0).any() else np.nan,swap_cap_hits=int(z[:,18].sum()),incomplete_target_days=int((z[:,19]<50).sum()),untradeable_selected_events=int((z[:,8]>0).sum()),frozen_held_events=int((z[:,9]>0).sum()),forced_exit_count=int(z[:,10].sum()),forced_exit_no_quote_count=int(z[:,11].sum()),beat_cap=np.mean(yr>cap.reindex(range(lo,hi+1)).to_numpy()) if hi<2026 else np.nan))
 pd.DataFrame(summary).to_csv(o/(tag+'_summary.csv'),index=False);pd.DataFrame(ann,columns=['strategy','cost_bps','year','return','oneway_turnover','discretionary_swaps','mandatory_fills','resets','assessments']).to_csv(o/(tag+'_annual.csv'),index=False)
 print(tag,'DONE',flush=True)
if __name__=='__main__':main()

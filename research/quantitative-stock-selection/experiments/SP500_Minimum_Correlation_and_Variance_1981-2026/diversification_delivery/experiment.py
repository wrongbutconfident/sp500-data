"""Point-in-time minimum-correlation & variance portfolio optimization."""
import argparse,ctypes as ct,hashlib,json,itertools,pathlib,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,duckdb
P=pathlib.Path
WINDOWS=[3,6,12,24,36,60,120]
FREQ={'M':1,'Q':3,'S':6,'A':12}
COST=[0,10,25,50]
PERIODS=[(1981,2025),(1981,1994),(1995,2009),(2010,2025),(1995,2025),(1981,1989),(1990,1999),(2000,2009),(2010,2019),(2020,2025),(2026,2026)]
EXPECTED='188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68'
def h(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--prices',required=True);p.add_argument('--inputs',required=True);p.add_argument('--prior',required=True);p.add_argument('--out',required=True);a=p.parse_args();i=P(a.inputs);prior=P(a.prior);o=P(a.out);o.mkdir(exist_ok=True,parents=True)
 expected=json.loads((prior/'manifest.json').read_text());assert h(a.prices)==expected['price_sha256']==EXPECTED
 assert h(i/'membership_intervals.parquet')==expected['membership_sha256']
 for f,dig in expected['prior_inputs'].items():assert h(i/f)==dig,f
 code=P(__file__).resolve().parent;subprocess.run(['g++','-O3','-march=native','-shared','-fPIC',str(code/'optimizer.cpp'),'-o',str(code/'optimizer.so')],check=True)
 lib=ct.CDLL(str(code/'optimizer.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.optimize.argtypes=[dp,ct.c_int,ip,dp,dp];lib.optimize.restype=None
 lib.simulate.argtypes=[ct.c_int,ct.c_int,dp,bp,bp,ip,ip,ip,dp,ct.c_int,ct.c_int,dp];lib.simulate.restype=None
 cal=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt']).sort_values('dt').reset_index(drop=True);dates=pd.DatetimeIndex(cal.dt);years=dates.year.to_numpy();cal['di']=np.arange(len(cal),dtype=np.int32)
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
 monthly=np.flatnonzero((years>=1981)&np.r_[True,dates.month[1:]!=dates.month[:-1]]);first=monthly[0];M=len(monthly)
 signals=[(w,obj,cap) for w in WINDOWS for obj in ['corr','var'] for cap in [2,3,5,10]]
 ns=len(signals);si=np.zeros((ns,M,50),np.int32);sw=np.zeros((ns,M,50));stats=[];hold=[];forecast=[];allrosters=[];oldco=pd.read_csv(i/'cohort.csv')
 pool=ThreadPoolExecutor(max_workers=7)
 for mi,day in enumerate(monthly):
  dt=dates[day];start=dt.replace(day=1);roster=np.flatnonzero(active[day])
  if dt.month==1:
   orig=set(oldco.loc[oldco.year==dt.year,'ticker']);now={names[j] for j in roster};assert orig==now;allrosters.append((str(dt.date()),len(now)))
  def run_window(item):
   wi,w=item
   lo=dates.searchsorted(start-pd.DateOffset(months=w));x=r[lo:day][:,roster];ok=np.isfinite(x).all(axis=0);ids=roster[ok];x=x[:,ok];sd=x.std(axis=0,ddof=1);ids=ids[sd>0];x=x[:,sd>0];sd=sd[sd>0];assert len(ids)>=50
   z=x-x.mean(axis=0);cov=np.ascontiguousarray((z.T@z)/(len(x)-1)*252);corr=np.ascontiguousarray(cov/np.sqrt(np.outer(cov.diagonal(),cov.diagonal())))
   cov_norm=cov/np.median(cov.diagonal())
   for oi,(obj,Q) in enumerate([('corr',corr),('var',cov_norm)]):
    inds=np.zeros((4,50),np.int32);weights=np.zeros((4,50));diag=np.zeros((4,3));lib.optimize(Q,len(ids),inds,weights,diag)
    assert np.all(np.diff(diag[:,0])<=1e-8)
    for ci,cap in enumerate([2,3,5,10]):
     k=wi*8+oi*4+ci;pos=inds[ci];ww=weights[ci];ix=ids[pos];assert len(set(ix))==50 and np.isclose(ww.sum(),1) and ww.min()>=.001-1e-9 and ww.max()<=cap/100+1e-9
     si[k,mi]=ix;sw[k,mi]=ww
     C=corr[np.ix_(pos,pos)];V=cov[np.ix_(pos,pos)];hhi=ww@ww;rho=(ww@C@ww-hhi)/(1-hhi);past_vol=np.sqrt(ww@V@ww)
     assert np.isclose(ww@Q[np.ix_(pos,pos)]@ww,diag[ci,0])
     stats.append((dt,w,obj,cap,len(ids),rho,(C.sum()-50)/2450,past_vol,np.sqrt(V.diagonal())@ww,1/hhi,ww.min(),ww.max(),diag[ci,0],int(diag[ci,1]),int(diag[ci,2]),int(np.sum(~np.isfinite(px[day,ix]))),dates[day-1]))
     hold.extend((dt,w,obj,cap,names[j],float(v)) for j,v in zip(ix,ww))
     # Conditional forward diagnostics: next 1/3/6/12 months, restrict to observed full horizon among selected. No influence on allocation.
     for horizon in [1,3,6,12]:
      end=start+pd.DateOffset(months=horizon)
      if end>pd.Timestamp('2026-01-01'):continue
      hi=dates.searchsorted(end);f=r[day+1:hi][:,ix];complete=np.isfinite(f).all(axis=0)&(np.nanstd(f,axis=0)>0);n=complete.sum()
      if n<2:continue
      fw=ww[complete];fw/=fw.sum();fc=np.corrcoef(f[:,complete],rowvar=False);pc=C[np.ix_(complete,complete)];hh=fw@fw
      forecast.append((dt,w,obj,cap,horizon,n,(fw@pc@fw-hh)/(1-hh),(fw@fc@fw-hh)/(1-hh),np.std(f[:,complete]@fw,ddof=1)*np.sqrt(252),float(ww[complete].sum())))
  list(pool.map(run_window,enumerate(WINDOWS)))
  if dt.month==1 and dt.year%5==0:print('selected',dt.date(),flush=True)
  if mi%60==0:np.savez_compressed(o/'selection_checkpoint.npz',si=si[:,:mi+1],sw=sw[:,:mi+1])
 pool.shutdown()
 pd.DataFrame(stats,columns=['date','lookback_months','objective','cap_pct','eligible','weighted_pair_corr','equal_pair_corr','estimated_portfolio_vol','mean_stock_vol','effective_holdings','min_weight','max_weight','objective_scaled','swaps','max_weight_iterations','execution_missing','latest_signal_date']).sort_values(['date','lookback_months','objective','cap_pct']).to_csv(o/'selection.csv',index=False)
 pd.DataFrame(hold,columns=['date','lookback_months','objective','cap_pct','ticker','target_weight']).sort_values(['date','lookback_months','objective','cap_pct','ticker']).to_csv(o/'holdings.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 pd.DataFrame(forecast,columns=['date','lookback_months','objective','cap_pct','horizon_months','complete_stocks','past_corr_same_subset','forward_corr','forward_vol','original_weight_covered']).sort_values(['date','lookback_months','objective','cap_pct','horizon_months']).to_csv(o/'forward_diagnostics.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 (o/'selection_checkpoint.npz').unlink(missing_ok=True);del r,hold,forecast
 print('selection complete',flush=True)
 # Forward-fill mark factors; actual quote mask separate. No future observations used.
 good=np.isfinite(px).astype(np.uint8);factor=np.ones_like(px);last=np.full(N,np.nan)
 for d in range(len(dates)):
  valid=good[d].astype(bool);observed=valid&np.isfinite(last)
  factor[d,observed]=px[d,observed]/last[observed];last[valid]=px[d,valid]
 del px
 F=np.ascontiguousarray(factor[first:]);G=np.ascontiguousarray(good[first:]);A=np.ascontiguousarray(active[first:]);D=len(F);dd=dates[first:];yy=years[first:];rf=cal.rf.to_numpy()[first:];assert np.isfinite(rf).all();monthidx=np.full(D,-1,np.int32);monthidx[monthly-first]=np.arange(M);months=np.asarray(dates[monthly].month,dtype=np.int32)
 keys=[(k,s,b) for k in range(ns) for s,b in itertools.product(FREQ,repeat=2)];labels=[f'{signals[k][0]}m|{signals[k][1]}|{signals[k][2]}|{s}|{b}' for k,s,b in keys]
 paths=np.empty((len(keys),D,3),dtype=np.float64);ann=[];summary=[];ev=[];capret=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
 masks={(l,h):(yy>=l)&(yy<=h) for l,h in PERIODS};ym={y:yy==y for y in range(1981,2027)}
 for j,(k,s,b) in enumerate(keys):
  w,obj,cap=signals[k];label=labels[j];out=np.empty((D,12));lib.simulate(D,N,F,G,A,monthidx,months,si[k],sw[k],FREQ[s],FREQ[b],out)
  assert np.isfinite(out).all() and (out[:,0]>0).all() and (out[:,4]>=0).all()
  paths[j]=out[:,:3];turn=out[:,1]+out[:,2]
  event=np.flatnonzero((out[:,6]>0)|(out[:,7]>0)|(out[:,10]>0))
  for d in event:ev.append((label,dd[d],*out[d,1:]))
  for bps in COST:
   d=out[:,0]*(1-bps/10000*out[:,1])*(1-bps/10000*out[:,2])-1
   ar={y:np.prod(1+d[mask])-1 for y,mask in ym.items()}
   for y,mask in ym.items():ann.append((label,bps,y,ar[y],turn[mask].sum(),out[mask,3].mean(),out[mask,4].mean(),out[mask,5].max()))
   for (lo,hi),mask in masks.items():
    x=d[mask];ex=x-rf[mask];wealth=np.cumprod(np.r_[1.,1+x]);yr=np.array([ar[y] for y in range(lo,hi+1)]);n=hi-lo+1;q=out[mask]
    summary.append(dict(strategy=label,lookback_months=w,objective=obj,cap_pct=cap,reselect=s,rebalance=b,cost_bps=bps,period=f'{lo}-{hi}',years=n,total_return=wealth[-1]-1,cagr=wealth[-1]**(1/n)-1 if hi!=2026 else np.nan,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),annual_vol=yr.std(ddof=1) if n>1 else np.nan,worst_year=yr.min(),mean_annual_oneway_turnover=turn[mask].sum()/(2*n),mean_holdings=q[:,3].mean(),min_holdings=q[:,3].min(),max_holdings=q[:,3].max(),mean_cash_weight=q[:,4].mean(),max_stale_weight=q[:,5].max(),selection_events=int(q[:,6].sum()),rebalance_events=int(q[:,7].sum()),untradeable_selected_events=int((q[:,8]>0).sum()),frozen_held_events=int((q[:,9]>0).sum()),forced_exit_count=int(q[:,10].sum()),forced_exit_no_quote_count=int(q[:,11].sum()),beat_cap=np.mean(yr>capret.reindex(range(lo,hi+1)).to_numpy()) if hi<2026 else np.nan))
  if j%64==0:print('simulated',j,'/',len(keys),flush=True)
 pd.DataFrame(summary).to_csv(o/'summary.csv',index=False);pd.DataFrame(ann,columns=['strategy','cost_bps','year','return','gross_turnover','mean_holdings','mean_cash','max_stale_weight']).to_csv(o/'annual.csv',index=False)
 pd.DataFrame(ev,columns=['strategy','date','exit_turn','trade_turn','held','cash','stale','reselect','rebalance','missing_selected','frozen_held','forced_exits','exit_no_quote']).to_csv(o/'events.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 # Fractional cost series reconstruct exactly from stored daily factors and notional; no duplicate 4x timeseries.
 np.savez_compressed(o/'daily_paths.npz',paths=paths,dates=dd.strftime('%Y-%m-%d').to_numpy(dtype='U10'),strategies=np.array(labels),fields=np.array(['gross_factor','exit_turn','trade_turn']))
 pd.DataFrame(allrosters,columns=['date','members']).to_csv(o/'annual_membership_audit.csv',index=False)
 (o/'manifest.json').write_text(json.dumps({'price_sha256':h(a.prices),'membership_sha256':h(i/'membership_intervals.parquet'),'prior_manifest_sha256':h(prior/'manifest.json'),'prior_inputs':expected['prior_inputs'],'strategies':len(keys),'costs':COST,'daily_rows':D,'start':str(dd[0].date()),'end':str(dd[-1].date()),'numpy':np.__version__,'pandas':pd.__version__,'duckdb':duckdb.__version__},indent=2))
 print('DONE',flush=True)
if __name__=='__main__':main()

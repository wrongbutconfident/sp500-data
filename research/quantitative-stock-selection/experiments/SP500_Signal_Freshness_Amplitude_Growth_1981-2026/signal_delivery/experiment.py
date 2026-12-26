import argparse,ctypes as ct,hashlib,json,itertools,pathlib,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,duckdb
from scipy.stats import spearmanr
P=pathlib.Path
KERNELS=[(f'{n}m',n,0) for n in [3,6,12,24,36,60,120]]+[('ew3',36,3),('ew6',36,6),('ew12',36,12)]
METHODS=['corr_eq','corr_iv','maxdiv','growth_eq','growth_corr_eq','growth_corr_iv','growth_maxdiv']
FREQ={'M':1,'Q':3,'S':6,'A':12};SCHEDULES=[('M','M'),('Q','M'),('S','M'),('A','M'),('A','A')]
COST=[0,10,25,50];PERIODS=[(1981,2025),(1981,1994),(1995,2009),(2010,2025),(1995,2025),(1981,1989),(1990,1999),(2000,2009),(2010,2019),(2020,2025),(2026,2026)]
EXPECTED='188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68'
def h(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def matrix(x,hl=0):
 if hl:
  w=2.**(-np.arange(len(x)-1,-1,-1)/(hl*252/12));w/=w.sum();z=(x-w@x)*np.sqrt(w[:,None]/(1-w@w));V=z.T@z*252
 else:
  z=x-x.mean(axis=0);V=z.T@z/(len(x)-1)*252
 V=np.ascontiguousarray(V);sd=np.sqrt(V.diagonal());R=np.ascontiguousarray(V/np.outer(sd,sd));return V,R,sd
def invvol(v):
 # proportional inverse volatility, clip to bounds, then find normalization multiplier
 inv=1/v;lo=0.;hi=1/inv.min()
 for _ in range(55):
  m=(lo+hi)/2
  if np.clip(m*inv,.001,.05).sum()>1:hi=m
  else:lo=m
 return np.clip((lo+hi)/2*inv,.001,.05)
def main():
 p=argparse.ArgumentParser();p.add_argument('--prices',required=True);p.add_argument('--inputs',required=True);p.add_argument('--prior',required=True);p.add_argument('--rankings',required=True);p.add_argument('--out',required=True);a=p.parse_args();i=P(a.inputs);prior=P(a.prior);o=P(a.out);o.mkdir(exist_ok=True,parents=True)
 expected=json.loads((prior/'manifest.json').read_text());assert h(a.prices)==expected['price_sha256']==EXPECTED;assert h(i/'membership_intervals.parquet')==expected['membership_sha256']
 for f,dig in expected['prior_inputs'].items():assert h(i/f)==dig,f
 code=P(__file__).resolve().parent;subprocess.run(['g++','-O3','-march=native','-shared','-fPIC',str(code/'optimizer.cpp'),'-o',str(code/'optimizer.so')],check=True)
 lib=ct.CDLL(str(code/'optimizer.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.equal_support.argtypes=[dp,ct.c_int,ip,ip];lib.equal_support.restype=None
 lib.maxdiv.argtypes=[dp,dp,ct.c_int,ip,dp,ip];lib.maxdiv.restype=None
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
 rank=pd.read_csv(a.rankings,usecols=['year','ticker','universe','provisional','percentile']);rank=rank[(rank.year<=2025)&(~rank.provisional)&(rank.universe=='beginning_of_year')].dropna(subset=['percentile']);assert not rank.duplicated(['year','ticker']).any()
 # Verify historical percentiles independently against prior annual cohort, average ties.
 cohort=pd.read_csv(i/'cohort.csv');co=cohort[cohort.year<=2025].dropna(subset=['annual_return']).copy()
 co['check']=co.groupby('year').annual_return.rank(method='average',ascending=True);nn=co.groupby('year').annual_return.transform('size');co['check']=(co.check-1)/(nn-1)*100
 rr=rank.merge(co[['year','ticker','check']],on=['year','ticker'],how='left');assert rr.check.notna().all() and np.max(abs(rr.percentile-rr.check))<1e-8
 grow={};cnt={}
 for y in range(1981,2027):
  z=rank[rank.year.between(y-10,y-1)].groupby('ticker').percentile.agg(['mean','count']);z=z[z['count']>=5];grow[y]=z['mean'];cnt[y]=z['count']
 signals=[(k[0],method) for k in KERNELS for method in METHODS];ns=len(signals);si=np.zeros((ns,M,50),np.int32);sw=np.zeros((ns,M,50));stats=[];hold=[];forecast=[];predict=[];rosters=[]
 pool=ThreadPoolExecutor(max_workers=5)
 for mi,day in enumerate(monthly):
  dt=dates[day];start=dt.replace(day=1);roster=np.flatnonzero(active[day]);growth=np.array([grow[dt.year].get(names[j],np.nan) for j in roster])
  if dt.month==1:
   assert {names[j] for j in roster}==set(cohort.loc[cohort.year==dt.year,'ticker']);rosters.append((dt,len(roster)))
  # Common historical eligibility, fixed sampled members for predictive experiment across windows.
  lo10=dates.searchsorted(start-pd.DateOffset(months=120));rh=r[lo10:day][:,roster];ok=np.isfinite(rh).all(axis=0);common=roster[ok];z=rh[:,ok];common=common[z.std(axis=0)>0]
  rng=np.random.default_rng(1729+mi);sample=np.sort(rng.choice(common,size=min(100,len(common)),replace=False));fut={}
  for horizon in [1,3,12]:
   end=start+pd.DateOffset(months=horizon)
   if end>pd.Timestamp('2026-01-01'):continue
   hi=dates.searchsorted(end);f=r[day+1:hi][:,sample];good=np.isfinite(f).all(axis=0);good[good]=f[:,good].std(axis=0)>0
   if good.sum()<3:continue
   V,R,sd=matrix(f[:,good]);fut[horizon]=(good,R,sd)
  def run_window(item):
   ki,(label,w,hl)=item;lo=dates.searchsorted(start-pd.DateOffset(months=w));x=r[lo:day][:,roster];good=np.isfinite(x).all(axis=0);good[good]=x[:,good].std(axis=0)>0;ids=roster[good];x=x[:,good];gg=growth[good];V,R,sd=matrix(x,hl);assert len(ids)>=50
   # Forecast accuracy uses identical sampled constituents and identical future coverage across all kernels.
   spos=np.searchsorted(ids,sample);assert np.array_equal(ids[spos],sample)
   for horizon,(fg,fr,fv) in fut.items():
    pos=spos[fg];ir=R[np.ix_(pos,pos)];tri=np.triu_indices(len(pos),1);pr=ir[tri];ar=fr[tri]
    predict.append((dt,label,horizon,len(pos),len(pr),float(spearmanr(pr,ar).statistic),np.sqrt(np.mean((pr-ar)**2)),np.mean(pr-ar),float(spearmanr(sd[pos],fv).statistic),np.sqrt(np.mean(np.log(sd[pos]/fv)**2))))
   elig=np.flatnonzero(np.isfinite(gg));order=elig[np.argsort(-gg[elig],kind='stable')];assert len(order)>=50
   gf=np.sort(order[:max(50,(len(order)+1)//2)])
   for isgrowth,u in [(False,np.arange(len(ids))),(True,gf)]:
    C=np.ascontiguousarray(R[np.ix_(u,u)]);Q=np.ascontiguousarray(V[np.ix_(u,u)]);v=np.ascontiguousarray(sd[u]);p=np.zeros(50,np.int32);st=np.zeros(1,np.int32);lib.equal_support(C,len(u),p,st)
    eq=np.full(50,.02);iv=invvol(v[p]);dp0=p.copy();dw=iv.copy();diag=np.zeros(2,np.int32);lib.maxdiv(Q,v,len(u),dp0,dw,diag)
    base=(iv@Q[np.ix_(p,p)]@iv)/(iv@v[p])**2;new=(dw@Q[np.ix_(dp0,dp0)]@dw)/(dw@v[dp0])**2;assert new<=base+1e-9
    variants=[(METHODS[4 if isgrowth else 0],u[p],eq,int(st[0]),0),(METHODS[5 if isgrowth else 1],u[p],iv,int(st[0]),0),(METHODS[6 if isgrowth else 2],u[dp0],dw,int(diag[0]),int(diag[1]))]
    if isgrowth:variants.append(('growth_eq',order[:50],eq,0,0))
    for method,pos,ww,swaps,it in variants:
     k=ki*len(METHODS)+METHODS.index(method);ix=ids[pos];assert len(set(ix))==50 and np.isclose(ww.sum(),1) and ww.min()>=.001-1e-9 and ww.max()<=.05+1e-9
     si[k,mi]=ix;sw[k,mi]=ww;C0=R[np.ix_(pos,pos)];V0=V[np.ix_(pos,pos)];risk=ww*sd[pos];b=risk/risk.sum();hh=b@b;rho=(b@C0@b-hh)/(1-hh);pvol=np.sqrt(ww@V0@ww);gval=gg[pos];nvalid=np.isfinite(gval).sum()
     stats.append((dt,label,method,len(ids),len(elig),len(u),float(np.nanmean(gval)),nvalid,rho,pvol,risk.sum()/pvol,np.std(risk)/risk.mean(),1/(ww@ww),ww.min(),ww.max(),swaps,it,int(np.sum(~np.isfinite(px[day,ix]))),dates[day-1],dt.year-1))
     hold.extend((dt,label,method,names[j],float(vv),float(grow[dt.year].get(names[j],np.nan)),int(cnt[dt.year].get(names[j],0))) for j,vv in zip(ix,ww))
     for horizon in [1,3,12]:
      end=start+pd.DateOffset(months=horizon)
      if end>pd.Timestamp('2026-01-01'):continue
      hi=dates.searchsorted(end);f=r[day+1:hi][:,ix];complete=np.isfinite(f).all(axis=0);complete[complete]=f[:,complete].std(axis=0)>0;n=complete.sum()
      if n<2:continue
      fw=ww[complete];coverage=fw.sum();fw/=coverage;fc,fr,fs=matrix(f[:,complete]);pb=fw*sd[pos][complete];pb/=pb.sum();fb=fw*fs;fb/=fb.sum();ph=pb@pb;fh=fb@fb
      future_rho=(fb@fr@fb-fh)/(1-fh);past_rho=(pb@C0[np.ix_(complete,complete)]@pb-ph)/(1-ph)
      # exact discrete Jensen gap for fixed constant weights rebalanced every daily interval, covered subset only.
      meanlog=np.mean(np.log1p(f[:,complete])@fw)*252;portlog=np.mean(np.log1p(f[:,complete]@fw))*252
      forecast.append((dt,label,method,horizon,n,coverage,past_rho,future_rho,np.sqrt(fw@fc@fw),np.std(fw*fs)/np.mean(fw*fs),meanlog,portlog,portlog-meanlog))
  list(pool.map(run_window,enumerate(KERNELS)))
  if dt.month==1 and dt.year%5==0:print('selected',dt.date(),flush=True)
  if mi%60==0:np.savez_compressed(o/'checkpoint.npz',si=si[:,:mi+1],sw=sw[:,:mi+1])
 pool.shutdown()
 pd.DataFrame(stats,columns=['date','kernel','method','eligible','growth_eligible','screened_universe','mean_prior_percentile','n_prior_percentile','estimated_risk_weighted_corr','estimated_vol','diversification_ratio','amplitude_cv','effective_holdings','min_weight','max_weight','swaps','max_iter','missing_execution','latest_signal_date','latest_growth_year']).sort_values(['date','kernel','method']).to_csv(o/'selection.csv',index=False)
 pd.DataFrame(hold,columns=['date','kernel','method','ticker','weight','prior_mean_percentile','prior_n_years']).sort_values(['date','kernel','method','ticker']).to_csv(o/'holdings.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 pd.DataFrame(forecast,columns=['date','kernel','method','horizon_months','n_complete','coverage','past_risk_weighted_corr','forward_risk_weighted_corr','forward_vol','forward_amplitude_cv','stock_log_growth_annualized','portfolio_log_growth_annualized','jensen_gap_annualized']).to_csv(o/'forward_diagnostics.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 pd.DataFrame(predict,columns=['date','kernel','horizon_months','n_complete','n_pairs','rho_rank_ic','rho_rmse','rho_bias','vol_rank_ic','log_vol_rmse']).to_csv(o/'freshness_forecasts.csv',index=False)
 pd.DataFrame(rosters,columns=['date','members']).to_csv(o/'annual_membership_audit.csv',index=False)
 (o/'checkpoint.npz').unlink(missing_ok=True);del r,hold,forecast;print('selection complete',flush=True)
 good=np.isfinite(px).astype(np.uint8);factor=np.ones_like(px);last=np.full(N,np.nan)
 for d in range(len(dates)):
  valid=good[d].astype(bool);observed=valid&np.isfinite(last);factor[d,observed]=px[d,observed]/last[observed];last[valid]=px[d,valid]
 del px
 F=np.ascontiguousarray(factor[first:]);G=np.ascontiguousarray(good[first:]);A=np.ascontiguousarray(active[first:]);D=len(F);dd=dates[first:];yy=years[first:];rf=cal.rf.to_numpy()[first:];assert np.isfinite(rf).all();monthidx=np.full(D,-1,np.int32);monthidx[monthly-first]=np.arange(M);months=np.asarray(dates[monthly].month,dtype=np.int32)
 keys=[(k,s,b) for k in range(ns) for s,b in SCHEDULES];labels=[f'{signals[k][0]}|{signals[k][1]}|{s}|{b}' for k,s,b in keys]
 paths=np.empty((len(keys),D,3),dtype=np.float64);ann=[];summary=[];ev=[];capret=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
 masks={(l,h):(yy>=l)&(yy<=h) for l,h in PERIODS};ym={y:yy==y for y in range(1981,2027)}
 for j,(k,s,b) in enumerate(keys):
  kernel,method=signals[k];label=labels[j];out=np.empty((D,12));lib.simulate(D,N,F,G,A,monthidx,months,si[k],sw[k],FREQ[s],FREQ[b],out)
  assert np.isfinite(out).all() and (out[:,0]>0).all() and (out[:,4]>=0).all()
  paths[j]=out[:,:3];turn=out[:,1]+out[:,2];event=np.flatnonzero((out[:,6]>0)|(out[:,7]>0)|(out[:,10]>0))
  for d in event:ev.append((label,dd[d],*out[d,1:]))
  for bps in COST:
   d=out[:,0]*(1-bps/10000*out[:,1])*(1-bps/10000*out[:,2])-1;ar={y:np.prod(1+d[mask])-1 for y,mask in ym.items()}
   for y,mask in ym.items():ann.append((label,bps,y,ar[y],turn[mask].sum(),out[mask,3].mean(),out[mask,4].mean(),out[mask,5].max()))
   for (lo,hi),mask in masks.items():
    x=d[mask];ex=x-rf[mask];wealth=np.cumprod(np.r_[1.,1+x]);yr=np.array([ar[y] for y in range(lo,hi+1)]);n=hi-lo+1;q=out[mask]
    summary.append(dict(strategy=label,kernel=kernel,method=method,reselect=s,rebalance=b,cost_bps=bps,period=f'{lo}-{hi}',years=n,total_return=wealth[-1]-1,cagr=wealth[-1]**(1/n)-1 if hi!=2026 else np.nan,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),annual_vol=yr.std(ddof=1) if n>1 else np.nan,worst_year=yr.min(),mean_annual_oneway_turnover=turn[mask].sum()/(2*n),mean_holdings=q[:,3].mean(),min_holdings=q[:,3].min(),max_holdings=q[:,3].max(),mean_cash_weight=q[:,4].mean(),max_stale_weight=q[:,5].max(),selection_events=int(q[:,6].sum()),untradeable_selected_events=int((q[:,8]>0).sum()),frozen_held_events=int((q[:,9]>0).sum()),forced_exit_count=int(q[:,10].sum()),forced_exit_no_quote_count=int(q[:,11].sum()),beat_cap=np.mean(yr>capret.reindex(range(lo,hi+1)).to_numpy()) if hi<2026 else np.nan))
  if j%50==0:print('simulated',j,'/',len(keys),flush=True)
 pd.DataFrame(summary).to_csv(o/'summary.csv',index=False);pd.DataFrame(ann,columns=['strategy','cost_bps','year','return','gross_turnover','mean_holdings','mean_cash','max_stale_weight']).to_csv(o/'annual.csv',index=False)
 pd.DataFrame(ev,columns=['strategy','date','exit_turn','trade_turn','held','cash','stale','reselect','rebalance','missing_selected','frozen_held','forced_exits','exit_no_quote']).to_csv(o/'events.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 np.savez_compressed(o/'daily_paths.npz',paths=paths,dates=dd.strftime('%Y-%m-%d').to_numpy(dtype='U10'),strategies=np.array(labels),fields=np.array(['gross_factor','exit_turn','trade_turn']))
 (o/'manifest.json').write_text(json.dumps({'price_sha256':h(a.prices),'membership_sha256':h(i/'membership_intervals.parquet'),'growth_rankings_sha256':h(a.rankings),'prior_manifest_sha256':h(prior/'manifest.json'),'prior_inputs':expected['prior_inputs'],'strategies':len(keys),'costs':COST,'daily_rows':D,'start':str(dd[0].date()),'end':str(dd[-1].date()),'numpy':np.__version__,'pandas':pd.__version__,'duckdb':duckdb.__version__},indent=2));print('DONE',flush=True)
if __name__=='__main__':main()

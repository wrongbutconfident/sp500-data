import argparse,ctypes as ct,hashlib,json,pathlib,subprocess
import numpy as np,pandas as pd,duckdb
P=pathlib.Path
def h(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
MODELS=['LV2/5','LV5/5','LV2/10','MinVar24m','GrowthCorr120m','GrowthCorrIV60m']
FREQ={'M':1,'Q':3,'S':6,'A':12}
COST=[0,10,25,50]
PERIODS=[(1981,2025),(1981,1994),(1995,2009),(2010,2025),(1981,1989),(1990,1999),(2000,2009),(2010,2019),(2020,2025),(2026,2026)]
def prepare_targets(freq,div,sig,out):
 rows=[]
 f=pd.read_csv(freq/'selection_holdings.csv.gz')
 for v,c in [(2,5),(5,5),(2,10)]:
  q=f[(f.vol_years==v)&(f.corr_years==c)][['date','ticker']].copy();q['weight']=.02;q['model']=f'LV{v}/{c}';rows.append(q)
 f=pd.read_csv(div/'holdings.csv.gz')
 q=f[(f.lookback_months==24)&(f.objective=='var')&(f.cap_pct==2)][['date','ticker','target_weight']].rename(columns={'target_weight':'weight'});q['model']='MinVar24m';rows.append(q)
 f=pd.read_csv(sig/'holdings.csv.gz')
 for k,m,n in [('120m','growth_corr_eq','GrowthCorr120m'),('60m','growth_corr_iv','GrowthCorrIV60m')]:
  q=f[(f.kernel==k)&(f.method==m)][['date','ticker','weight']].copy();q['model']=n;rows.append(q)
 pd.concat(rows).sort_values(['model','date','ticker']).to_csv(out,index=False,compression='gzip')
def risk_matrices(r,monthly,months,si,sf,first):
 D=len(r)-first;out=[np.full((D,50,50),np.nan,np.float32) for _ in range(2)]
 starts=np.flatnonzero((months-1)%sf==0)
 L=756;dec=np.exp2(-1/np.array([63.,126.,252.]))
 for j,mi in enumerate(starts):
  a=monthly[mi];b=monthly[starts[j+1]] if j+1<len(starts) else len(r);ids=si[mi]
  x=r[max(0,a-L):b][:,ids].copy();valid=np.isfinite(x).all(axis=1);x[~valid]=0;offset=max(0,a-L);n=a-offset
  xx=x[:n];w=dec[:,None]**np.arange(n-1,-1,-1)[None,:]*valid[:n]
  S0=w.sum(axis=1);SS=(w*w).sum(axis=1);S1=w@xx;S2=np.stack([(xx.T*ww)@xx for ww in w]);count=int(valid[:n].sum())
  for d in range(a,b):
   if count>=60 and min(S0)>0:
    den=S0-SS/S0;V=(S2-S1[:,:,None]*S1[:,None,:]/S0[:,None,None])/den[:,None,None]*252
    vv=np.diagonal(V,axis1=1,axis2=2)
    if np.min(vv)>1e-14:
     sd=np.sqrt(vv)
     for h in range(2):
      z=sd[0]/sd[h+1];out[h][d-first]=V[h+1]*z[:,None]*z[None,:]
   p=d-offset;S0*=dec;SS*=dec**2;S1*=dec[:,None];S2*=dec[:,None,None]
   if p>=L and valid[p-L]:
    z=x[p-L];u=dec**L;S0-=u;SS-=u*u;S1-=u[:,None]*z;S2-=u[:,None,None]*np.outer(z,z);count-=1
   if valid[p]:
    z=x[p];S0+=1;SS+=1;S1+=z;S2+=np.outer(z,z);count+=1
 return out
def main():
 p=argparse.ArgumentParser()
 for n in ['prices','inputs','targets','prior-manifest','out']:p.add_argument('--'+n,required=True)
 p.add_argument('--frequency');p.add_argument('--diversification');p.add_argument('--signal');a=p.parse_args();o=P(a.out);o.mkdir(parents=True,exist_ok=True);i=P(a.inputs);tg=P(a.targets)
 expected=json.loads(P(a.prior_manifest).read_text());assert h(a.prices)==expected['price_sha256']=='188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68';assert h(i/'membership_intervals.parquet')==expected['membership_sha256']
 for f,d in expected['prior_inputs'].items():assert h(i/f)==d
 if not tg.exists():prepare_targets(P(a.frequency),P(a.diversification),P(a.signal),tg)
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
 good=np.isfinite(px).astype(np.uint8);factor=np.ones_like(px);last=np.full(N,np.nan)
 for d in range(len(dates)):
  valid=good[d].astype(bool);observed=valid&np.isfinite(last);factor[d,observed]=px[d,observed]/last[observed];last[valid]=px[d,valid]
 del px
 F=np.ascontiguousarray(factor[first:]);G=np.ascontiguousarray(good[first:]);A=np.ascontiguousarray(active[first:]);D=len(F);dd=dates[first:];yy=years[first:];rf=cal.rf.to_numpy()[first:];assert np.isfinite(rf).all();mid=np.full(D,-1,np.int32);mid[monthly-first]=np.arange(M);months=np.asarray(dates[monthly].month,dtype=np.int32)
 code=P(__file__).resolve().parent;subprocess.run(['g++','-O3','-shared','-fPIC',str(code/'engine.cpp'),'-o',str(code/'engine.so')],check=True);lib=ct.CDLL(str(code/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS');fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
 lib.run.argtypes=[ct.c_int,ct.c_int,dp,bp,bp,ip,ip,ip,dp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.c_double,fp,dp];lib.run.restype=None
 target=pd.read_csv(tg,parse_dates=['date']);summary=[];ann=[];labels=[];events=[]
 rules=[(f'calendar_{b}',0,ff,0,0,0,0) for b,ff in FREQ.items()]
 for mode,ts in [(1,[.1,.2,.3,.5,.75,1.]),(2,[.025,.05,.1,.2])]:
  for t in ts:
   for partial in [0,1]:rules.append((f'{"relative" if mode==1 else "aggregate"}_{t:g}_{"inner" if partial else "full"}',mode,0,t,partial,0,0))
 for mode,t in [(1,.2),(1,.5),(2,.05)]:
  for horizon in [.25,1.]:
   for ci,hl in enumerate([6,12]):rules.append((f'{"relative" if mode==1 else "aggregate"}_{t:g}_gate_{horizon:g}y_corr{hl}m',mode,0,t,0,horizon,ci))
 # Store canonical gross factors and two turnover legs in lossless group-level compressed arrays.
 cap=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
 ym={y:yy==y for y in range(1981,2027)};masks={(lo,hi):(yy>=lo)&(yy<=hi) for lo,hi in PERIODS}
 for model in MODELS:
  z=target[target.model==model];si=[];sw=[]
  for d in monthly:
   q=z[z.date==dates[d]].sort_values('ticker');assert len(q)==50 and q.ticker.nunique()==50,(model,dates[d],len(q));ids=[idx[k] for k in q.ticker];assert active[d,ids].all();w=q.weight.to_numpy();assert abs(w.sum()-1)<1e-8;si.append(ids);sw.append(w)
  si=np.ascontiguousarray(si,np.int32);sw=np.ascontiguousarray(sw,np.float64)
  for s,sf in FREQ.items():
   risk=risk_matrices(r,monthly,months,si,sf,first);group=[]
   for name,mode,bf,t,partial,horizon,ci in rules:
    label=f'{model}|{s}|{name}';labels.append(label);out=np.empty((D,18));lib.run(D,N,F,G,A,mid,months,si,sw,sf,mode,bf,t,partial,horizon,risk[ci],out)
    assert np.isfinite(out).all() and (out[:,0]>0).all() and (out[:,4]>=0).all();group.append(out[:,:3].copy());turn=out[:,1]+out[:,2]
    event=np.flatnonzero((out[:,7]>0)|(out[:,10]>0)|(out[:,12]>0))
    # Compact audit: monthly / annual aggregation below; per-day events reconstructable from source.
    for bps in COST:
     net=out[:,0]*(1-bps/10000*out[:,1])*(1-bps/10000*out[:,2])-1;ar={y:np.prod(1+net[mask])-1 for y,mask in ym.items()}
     for y,mask in ym.items():
      q=out[mask];ann.append((label,bps,y,ar[y],turn[mask].sum(),int(q[:,15].sum()),int(q[:,12].sum()),int(q[:,13].sum()),int(q[:,14].sum())))
     for (lo,hi),mask in masks.items():
      x=net[mask];ex=x-rf[mask];wealth=np.cumprod(np.r_[1.,1+x]);yr=np.array([ar[y] for y in range(lo,hi+1)]);n=hi-lo+1;q=out[mask]
      summary.append(dict(strategy=label,model=model,reselect=s,rule=name,cost_bps=bps,period=f'{lo}-{hi}',years=n,total_return=wealth[-1]-1,cagr=wealth[-1]**(1/n)-1 if hi!=2026 else np.nan,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),worst_year=yr.min(),mean_annual_oneway_turnover=turn[mask].sum()/(2*n),mean_holdings=q[:,3].mean(),min_holdings=q[:,3].min(),mean_cash_weight=q[:,4].mean(),max_stale_weight=q[:,5].max(),selection_events=int(q[:,6].sum()),reset_events=int(q[:,7].sum()),optional_resets=int(q[:,15].sum()),triggers=int(q[:,12].sum()),gate_rejects=int(q[:,13].sum()),unusable_triggers=int(q[:,14].sum()),untradeable_selected_events=int((q[:,8]>0).sum()),frozen_held_events=int((q[:,9]>0).sum()),forced_exit_count=int(q[:,10].sum()),forced_exit_no_quote_count=int(q[:,11].sum()),beat_cap=np.mean(yr>cap.reindex(range(lo,hi+1)).to_numpy()) if hi<2026 else np.nan))
   del risk
   np.savez_compressed(o/(model.replace('/','-')+'_'+s+'.npz'),paths=np.array(group),dates=dd.strftime('%Y-%m-%d').to_numpy(dtype='U10'),rules=np.array([x[0] for x in rules]),fields=np.array(['gross_factor','exit_turn','trade_turn']))
   pd.DataFrame(summary).to_csv(o/'summary.csv',index=False);pd.DataFrame(ann,columns=['strategy','cost_bps','year','return','gross_turnover','optional_resets','triggers','gate_rejects','unusable_triggers']).to_csv(o/'annual.csv',index=False)
   print('completed',model,s,len(labels),flush=True)
 (o/'manifest.json').write_text(json.dumps(dict(price_sha256=h(a.prices),targets_sha256=h(tg),prior_manifest_sha256=h(a.prior_manifest),membership_sha256=expected['membership_sha256'],prior_inputs=expected['prior_inputs'],strategies=len(labels),daily_rows=D,start=str(dd[0].date()),end=str(dd[-1].date()),costs=COST),indent=2))
if __name__=='__main__':main()

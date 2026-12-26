"""Frozen S&P 500 frequency study. No repository writes; only output directory."""
import argparse, hashlib, json, pathlib, itertools
import numpy as np, pandas as pd, duckdb
P=pathlib.Path
PAIRS=[(1,3),(2,5),(2,10),(5,5),(1,0),(2,0),(5,0)]
FREQS={'M':1,'Q':3,'S':6,'A':12}
COSTS=[0,10,25,50]
PERIODS=[(1981,2025),(1981,1994),(1995,2009),(2010,2025),(1995,2025),(1981,1989),(1990,1999),(2000,2009),(2010,2019),(2020,2025),(2026,2026)]
def h(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--prices',required=True);ap.add_argument('--membership',required=True);ap.add_argument('--inputs',required=True);ap.add_argument('--prior-results',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 i=P(a.inputs);o=P(a.out);o.mkdir(parents=True,exist_ok=True);prior=P(a.prior_results)
 expected=json.loads((prior/'manifest.json').read_text());assert h(a.prices)==expected['price_sha256'];assert h(a.membership)==json.loads((i/'prior_study_manifest.json').read_text())['input_sha256']['membership_intervals.parquet']
 for f,digest in expected['inputs'].items():assert h(i/f)==digest,f
 cal=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt']).sort_values('dt').reset_index(drop=True);dates=pd.DatetimeIndex(cal.dt);cal['di']=np.arange(len(cal),dtype=np.int32);years=dates.year.to_numpy()
 c=duckdb.connect();c.execute('set threads=4');members=c.execute('select * from read_parquet(?)',[a.membership]).df()
 names=sorted(members.ticker.unique());idx={t:j for j,t in enumerate(names)};N=len(names)
 c.register('tm',pd.DataFrame({'ticker':names,'ti':np.arange(N,dtype=np.int32)}));c.register('cal',cal[['dt','di']]);c.register('no',pd.read_csv(i/'no_trade_days.csv',parse_dates=['date']))
 q=c.execute("""select cal.di,tm.ti,p.adj_close from read_parquet(?) p join tm using(ticker) join cal on p.date::date=cal.dt::date anti join no n on n.ticker=p.ticker and n.date::date=p.date::date where p.adj_close>0 and isfinite(p.adj_close) and p.source!='carried-patch'""",[a.prices]).fetchnumpy()
 px=np.full((len(dates),N),np.nan);px[q['di'],q['ti']]=q['adj_close'];del q;c.close()
 active=np.zeros_like(px,dtype=bool)
 for row in members.itertuples():
  lo=dates.searchsorted(row.start);hi=len(dates) if pd.isna(row.end) else dates.searchsorted(row.end);active[lo:hi,idx[row.ticker]]=True
 r=np.full_like(px,np.nan)
 with np.errstate(invalid='ignore',divide='ignore'):r[1:]=px[1:]/px[:-1]-1
 monthly=np.flatnonzero((years>=1981)&np.r_[True,dates.month[1:]!=dates.month[:-1]])
 oldco=pd.read_csv(i/'cohort.csv');oldhold=pd.read_csv(prior/'holdings.csv');oldhold=oldhold[oldhold.strategy.str.startswith('unrestricted|')]
 roster_audit=[];annual_audit=[];choices={};selections=[];holdings=[]
 for day in monthly:
  dt=dates[day];start=dt.replace(day=1);roster=np.flatnonzero(active[day]);hist={};elig={};vol={};corr={}
  for n in [1,2,3,5,10]:
   lo=dates.searchsorted(start-pd.DateOffset(years=n));x=r[lo:day][:,roster];good=np.isfinite(x).all(axis=0)
   pos=np.flatnonzero(good);x=x[:,pos];sd=x.std(axis=0,ddof=1);nz=sd>0;pos=pos[nz];x=x[:,nz];sd=sd[nz];elig[n]=pos;vol[n]=sd*np.sqrt(252)
   if n in [3,5,10]:
    z=x-x.mean(axis=0);z/=np.sqrt((z*z).sum(axis=0));corr[n]=z.T@z
  chosen=[]
  if dt.month==1:
   original=set(oldco.loc[oldco.year==dt.year,'ticker']);actual={names[j] for j in roster}
   roster_audit.append((dt,len(original),len(actual),';'.join(sorted(original-actual)),';'.join(sorted(actual-original))))
  for v,w in PAIRS:
   u=elig[v] if w==0 else np.intersect1d(elig[v],elig[w])
   order=u[np.argsort(vol[v][np.searchsorted(elig[v],u)],kind='stable')]
   selected=[];loc=[]
   for j in order:
    if w:
     ci=np.searchsorted(elig[w],j)
     if loc and np.any(corr[w][ci,loc]>.5+1e-12):continue
     loc.append(ci)
    selected.append(j)
    if len(selected)==50:break
   sels=roster[np.array(selected,dtype=int)];chosen.append(sels)
   off=corr[w][np.ix_(loc,loc)][np.triu_indices(len(loc),1)] if w else np.array([])
   maxrho=off.max() if len(off) else np.nan
   assert not w or not len(off) or maxrho<=.5+1e-12
   selections.append((dt,v,w,len(roster),len(u),len(sels),maxrho,np.sum(~np.isfinite(px[day,sels])),dates[day-1]))
   holdings.extend((dt,v,w,names[j],k+1) for k,j in enumerate(sels))
   if dt.month==1:
    label=f'unrestricted|{v}y|'+(f'{w}y' if w else 'none')
    prev=set(oldhold.loc[(oldhold.year==dt.year)&(oldhold.strategy==label),'ticker']);now={names[j] for j in sels}
    annual_audit.append((dt,v,w,len(prev),len(now),len(prev&now),';'.join(sorted(prev-now)),';'.join(sorted(now-prev))))
  choices[day]=chosen
  if dt.month==1 and dt.year%5==0:print('selected',dt.date(),flush=True)
 pd.DataFrame(roster_audit,columns=['date','prior_n','interval_n','prior_only','interval_only']).to_csv(o/'annual_membership_reconciliation.csv',index=False)
 pd.DataFrame(annual_audit,columns=['date','vol_years','corr_years','prior_n','now_n','overlap','prior_only','now_only']).to_csv(o/'annual_selection_reconciliation.csv',index=False)
 selection=pd.DataFrame(selections,columns=['date','vol_years','corr_years','members','eligible','selected','max_pair_corr','untradeable_at_execution','latest_signal_date']);selection.to_csv(o/'selection.csv',index=False)
 pd.DataFrame(holdings,columns=['date','vol_years','corr_years','ticker','selection_rank']).to_csv(o/'selection_holdings.csv.gz',index=False)
 del r
 keys=[(v,w,s,b) for v,w in PAIRS for s,b in itertools.product(FREQS,repeat=2)]
 labels=[f'{v}y/{w}y|{s}|{b}' if w else f'{v}y/none|{s}|{b}' for v,w,s,b in keys];K=len(keys)
 W=np.zeros((K,N));cash=np.ones(K);S=np.zeros_like(W,dtype=bool)
 first=monthly[0];lastpx=np.full(N,np.nan);lastday=np.full(N,-1,dtype=int)
 # Marks from earlier data never create exposure.
 for day in range(first):
  good=np.isfinite(px[day]);lastpx[good]=px[day,good];lastday[good]=day
 daily=np.zeros((len(dates)-first,K,len(COSTS)));turn=np.zeros((len(dates)-first,K));nh=np.zeros_like(turn);nc=np.zeros_like(turn);stale=np.zeros_like(turn)
 events=[];exits=[];portfolio_events=[]
 for day in range(first,len(dates)):
  dt=dates[day];j=day-first;good=np.isfinite(px[day]);valid=good&np.isfinite(lastpx)
  # Forced removals at preceding observed mark; on first excluded session no future quote used.
  ex=~active[day];exW=W[:,ex];exit_turn=exW.sum(axis=1)
  if np.any(exit_turn):
   for ti in np.flatnonzero(ex & (W>0).any(axis=0)):
    exits.append((dt,names[ti],str(dates[lastday[ti]].date()) if lastday[ti]>=0 else '',day-lastday[ti],int(np.count_nonzero(W[:,ti])),float(W[:,ti].max()),bool(good[ti])))
  cash+=exit_turn;W[:,ex]=0;S[:,ex]=False
  factor=np.ones(N);factor[valid]=px[day,valid]/lastpx[valid];W*=factor
  nav=W.sum(axis=1)+cash;assert (nav>0).all();W/=nav[:,None];cash/=nav
  lastpx[good]=px[day,good];lastday[good]=day
  t=np.zeros(K)
  if day in choices:
   month=dt.month
   for k,(v,w,s,b) in enumerate(keys):
    select=(month-1)%FREQS[s]==0;reb=(month-1)%FREQS[b]==0
    if not (select or reb):continue
    old=W[k].copy();oldS=S[k].copy()
    if select:
     S[k]=False;S[k,choices[day][PAIRS.index((v,w))]]=True
    target=old.copy();frozen=(old>0)&~good;liquid=1-old[frozen].sum();available=S[k]&good
    if reb or not oldS.any():
     target[~frozen]=0
     if S[k].sum():
      # Untradeable selected slots retain intended allocation as cash.
      denom=int(S[k].sum()-np.sum(S[k]&frozen));target[available]=liquid/denom if denom else 0
    else:
     # Reselection-only: new names receive equal slots, retained relative
     # weight ratios unchanged. If no additions, retain cash and weights.
     target[~S[k]&~frozen]=0
     new=S[k]&~oldS;newgood=new&good;retained=S[k]&oldS&good
     if new.any():
      slot=min(1/max(S[k].sum(),1),liquid/max(new.sum(),1));target[newgood]=slot
      residual=max(0.,liquid-slot*new.sum())
      if retained.any():
       if target[retained].sum()>0:target[retained]*=residual/target[retained].sum()
       else:target[retained]=residual/retained.sum()
      # Missing new slots and residual when no incumbent are cash.
    W[k]=target;cash[k]=max(0.,1-target.sum());t[k]=np.abs(target-old).sum()
    assert target.sum()<=1+1e-9 and (target>=0).all()
    events.append((dt,labels[k],select,reb,int(S[k].sum()),int(np.count_nonzero(target)),int((S[k]&~good).sum()),int(frozen.sum()),float(cash[k]),float(t[k]),float(exit_turn[k])))
    for ti in np.flatnonzero((np.abs(target-old)>1e-12)):
     portfolio_events.append((dt,labels[k],names[ti],float(old[ti]),float(target[ti]),bool(S[k,ti])))
  turn[j]=exit_turn+t;nh[j]=(W>1e-12).sum(axis=1);nc[j]=cash;stale[j]=W[:,~good].sum(axis=1)
  for l,bps in enumerate(COSTS):daily[j,:,l]=nav*(1-exit_turn*bps/10000)*(1-t*bps/10000)-1
  if dt.month==1 and (day in choices) and dt.year%5==0:print('simulated',dt.date(),flush=True)
 ev=pd.DataFrame(events,columns=['date','strategy','reselect','rebalance','selected','held','selected_untradeable','frozen_held','cash_weight','trade_gross','forced_exit_gross']);ev.to_csv(o/'trade_events.csv.gz',index=False)
 pd.DataFrame(exits,columns=['date','ticker','last_observed_date','staleness_sessions','n_strategies','max_weight','removal_day_quote_exists']).to_csv(o/'forced_exit_audit.csv',index=False)
 pd.DataFrame(portfolio_events,columns=['date','strategy','ticker','pretrade_weight','posttrade_weight','selected']).to_csv(o/'weight_changes.csv.gz',index=False)
 dd=dates[first:];yy=years[first:];rf=cal.rf.to_numpy()[first:];assert np.isfinite(rf).all();export=pd.DataFrame(daily.reshape(len(dd),-1),index=dd,columns=[f'{label}|{bps}bps' for label in labels for bps in COSTS]);export.index.name='date';export.to_csv(o/'daily_returns.csv.gz',float_format='%.10g')
 pd.DataFrame(turn,index=dd,columns=labels).to_csv(o/'daily_gross_turnover.csv.gz',float_format='%.9g',index_label='date')
 annual=[];summary=[];cap=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
 for k,(v,w,s,b) in enumerate(keys):
  e=ev[ev.strategy==labels[k]]
  for l,bps in enumerate(COSTS):
   d=daily[:,k,l];ar={}
   for y in range(1981,2027):
    mask=yy==y;ar[y]=np.prod(1+d[mask])-1;annual.append((labels[k],bps,y,ar[y],turn[mask,k].sum(),nh[mask,k].mean(),nc[mask,k].mean(),stale[mask,k].max()))
   for lo,hi in PERIODS:
    mask=(yy>=lo)&(yy<=hi);x=d[mask];ex=x-rf[mask];wealth=np.cumprod(np.r_[1.,1+x]);yr=np.array([ar[y] for y in range(lo,hi+1)]);n=hi-lo+1;es=e[(e.date.dt.year>=lo)&(e.date.dt.year<=hi)&e.reselect]
    summary.append(dict(strategy=labels[k],vol_years=v,corr_years=w,reselect=s,rebalance=b,cost_bps=bps,period=f'{lo}-{hi}',years=n,total_return=wealth[-1]-1,cagr=wealth[-1]**(1/n)-1 if hi!=2026 else np.nan,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),annual_vol=yr.std(ddof=1) if n>1 else np.nan,worst_year=yr.min(),mean_annual_gross_turnover=turn[mask,k].sum()/n,mean_annual_oneway_turnover=turn[mask,k].sum()/(2*n),mean_holdings=nh[mask,k].mean(),min_holdings=nh[mask,k].min(),mean_cash_weight=nc[mask,k].mean(),max_stale_weight=stale[mask,k].max(),incomplete_selections=int((es.selected<50).sum()),selection_events=len(es),mean_selected=es.selected.mean(),beat_cap=np.mean(yr>cap.reindex(range(lo,hi+1)).to_numpy()) if hi<2026 else np.nan))
 pd.DataFrame(annual,columns=['strategy','cost_bps','year','return','gross_turnover','mean_holdings','mean_cash','max_stale_weight']).to_csv(o/'annual.csv',index=False)
 pd.DataFrame(summary).to_csv(o/'summary.csv',index=False)
 pd.DataFrame({'year':cap.index,'annual_return':cap.values}).to_csv(o/'cap_weighted_annual_reference.csv',index=False)
 (o/'manifest.json').write_text(json.dumps({'price_sha256':h(a.prices),'membership_sha256':h(a.membership),'prior_inputs':expected['inputs'],'prior_manifest_sha256':h(prior/'manifest.json'),'start':str(dd[0].date()),'end':str(dd[-1].date()),'strategies':K,'costs':COSTS,'numpy':np.__version__,'pandas':pd.__version__,'duckdb':duckdb.__version__},indent=2))
 print('DONE',flush=True)
if __name__=='__main__':main()

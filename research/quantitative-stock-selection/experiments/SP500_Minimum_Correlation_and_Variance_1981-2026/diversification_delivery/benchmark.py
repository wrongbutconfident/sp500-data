"""Reconcile C++ execution with previous equal-weight control and realized correlation."""
import pathlib,ctypes as ct,sys
import numpy as np,pandas as pd,duckdb
p=pathlib.Path(sys.argv[1]);i=pathlib.Path(sys.argv[2]);prior=pathlib.Path(sys.argv[3]);o=pathlib.Path(sys.argv[4]);o.mkdir(exist_ok=True,parents=True)
cal=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt']).sort_values('dt').reset_index(drop=True);dates=pd.DatetimeIndex(cal.dt);years=dates.year.to_numpy();cal['di']=np.arange(len(cal),dtype=np.int32)
c=duckdb.connect();c.execute('set threads=4');members=c.execute('select * from read_parquet(?)',[str(i/'membership_intervals.parquet')]).df();names=sorted(members.ticker.unique());idx={t:j for j,t in enumerate(names)};N=len(names)
c.register('tm',pd.DataFrame({'ticker':names,'ti':np.arange(N,dtype=np.int32)}));c.register('cal',cal[['dt','di']]);c.register('no',pd.read_csv(i/'no_trade_days.csv',parse_dates=['date']))
q=c.execute("""select cal.di,tm.ti,p.adj_close from read_parquet(?) p join tm using(ticker) join cal on p.date::date=cal.dt::date anti join no n on n.ticker=p.ticker and n.date::date=p.date::date where p.adj_close>0 and isfinite(p.adj_close) and p.source!='carried-patch'""",[str(p)]).fetchnumpy()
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
F=np.ascontiguousarray(factor[first:]);G=np.ascontiguousarray(good[first:]);A=np.ascontiguousarray(active[first:]);D=len(F);dd=dates[first:];monthidx=np.full(D,-1,np.int32);monthidx[monthly-first]=np.arange(M);months=np.asarray(dates[monthly].month,dtype=np.int32)
lib=ct.CDLL(str(pathlib.Path(__file__).resolve().parent/'optimizer.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
lib.simulate.argtypes=[ct.c_int,ct.c_int,dp,bp,bp,ip,ip,ip,dp,ct.c_int,ct.c_int,dp];lib.simulate.restype=None
h=pd.read_csv(prior/'selection_holdings.csv.gz',parse_dates=['date']);rows=[];checks=[]
previous=pd.read_csv(prior/'daily_returns.csv.gz',index_col=0,parse_dates=True,usecols=['date','2y/5y|A|M|10bps','5y/5y|S|M|10bps','1y/3y|A|A|10bps','2y/10y|M|M|10bps'])
for (v,w),g in h.groupby(['vol_years','corr_years']):
 si=np.array([[idx[t] for t in gg.sort_values('selection_rank').ticker] for _,gg in g.groupby('date')],dtype=np.int32);sw=np.full_like(si,.02,dtype=float)
 for mi,day in enumerate(monthly):
  dt=dates[day];start=dt.replace(day=1);ix=si[mi];lo=dates.searchsorted(start-pd.DateOffset(years=w if w else v));past=r[lo:day][:,ix];pc=np.corrcoef(past,rowvar=False)
  for horizon in [1,3,6,12]:
   end=start+pd.DateOffset(months=horizon)
   if end>pd.Timestamp('2026-01-01'):continue
   hi=dates.searchsorted(end);f=r[day+1:hi][:,ix];complete=np.isfinite(f).all(axis=0)&(np.nanstd(f,axis=0)>0);n=complete.sum()
   if n<2:continue
   fc=np.corrcoef(f[:,complete],rowvar=False);C=pc[np.ix_(complete,complete)];rows.append((dt,v,w,horizon,n,(C.sum()-n)/(n*(n-1)),(fc.sum()-n)/(n*(n-1)),f[:,complete].mean(axis=1).std(ddof=1)*np.sqrt(252),n/50))
 for s,b in [(12,1),(6,1),(12,12),(1,1)]:
  trans={12:'A',6:'S',1:'M'};label=f'{v}y/{w}y|{trans[s]}|{trans[b]}|10bps'
  if label not in previous:continue
  out=np.empty((D,12));lib.simulate(D,N,F,G,A,monthidx,months,si,sw,s,b,out);ret=out[:,0]*(1-.001*out[:,1])*(1-.001*out[:,2])-1
  error=np.max(abs(ret-previous[label].values));checks.append((label,error,np.prod(1+ret[dd.year<=2025])**(1/45)-1,np.prod(1+previous[label].values[dd.year<=2025])**(1/45)-1));assert error<1e-8,(label,error)
pd.DataFrame(checks,columns=['strategy','max_daily_abs_difference','new_cagr','prior_cagr']).to_csv(o/'execution_reconciliation.csv',index=False)
pd.DataFrame(rows,columns=['date','vol_years','corr_years','horizon_months','complete_stocks','past_corr_same_subset','forward_corr','forward_vol','coverage']).to_csv(o/'prior_forward_diagnostics.csv.gz',index=False)
print(checks)

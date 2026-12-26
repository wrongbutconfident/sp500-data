"""Point-in-time lookback grid. Run against frozen Sharpe 50 inputs and original Parquet."""
import argparse,pathlib,sys,hashlib,json
import numpy as np,pandas as pd,duckdb
from scipy.stats import spearmanr
WINDOWS={'3m':3,'6m':6,'1y':12,'2y':24,'3y':36,'5y':60,'10y':120}
HORIZONS={'3m':3,'6m':6,'1y':12,'3y':36,'5y':60}
YEARS=range(1981,2027)
EXPECTED='188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68'
def annualized(x,days): return np.std(x,axis=0,ddof=1)*np.sqrt(days)
def matrix(x):
 x=x-x.mean(axis=0); n=np.sqrt((x*x).sum(axis=0)); x=x/n
 return np.clip(x.T@x,-1,1)
def rankcorr(x,y):
 return float(spearmanr(x,y).statistic)
def main():
 p=argparse.ArgumentParser();p.add_argument('--prices',default='../input/prices.parquet');p.add_argument('--prior',default='../sharpe_run');p.add_argument('--out',default='results');a=p.parse_args()
 i=pathlib.Path(a.prior)/'input';o=pathlib.Path(a.out);o.mkdir(exist_ok=True,parents=True)
 with open(a.prices,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==EXPECTED,'Frozen price hash mismatch'
 sys.path.insert(0,str(pathlib.Path(a.prior).resolve()));from backtest_sharpe import build_market,metrics
 d=pd.read_csv(i/'cohort.csv',low_memory=False);m=pd.read_csv(i/'first_day_marks.csv',low_memory=False)
 cal=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt']).sort_values('dt').reset_index(drop=True);cal['year']=cal.dt.dt.year
 dates=pd.DatetimeIndex(cal.dt); cal['di']=np.arange(len(cal),dtype=np.int32)
 rf=cal.groupby('year').rf.agg(lambda x:np.prod(1+x.dropna())-1)
 b=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
 c=duckdb.connect();c.execute('set threads=4')
 c.execute("create table prices as select ticker,date::date dt,adj_close,source from read_parquet(?) where year(date)>=1970",[a.prices])
 names=sorted(set(d.ticker)|set(c.sql('select distinct ticker from prices').df().ticker));idx={t:j for j,t in enumerate(names)}
 tm=pd.DataFrame({'ticker':names,'ti':np.arange(len(names),dtype=np.int32)})
 c.register('tm',tm);c.register('cal',cal[['dt','di']]);no=pd.read_csv(i/'no_trade_days.csv',parse_dates=['date']);c.register('no',no)
 q=c.execute("""select cal.di,tm.ti,p.adj_close from prices p join tm using(ticker) join cal on p.dt=cal.dt::date anti join no n on n.ticker=p.ticker and n.date::date=p.dt where p.adj_close>0 and isfinite(p.adj_close) and p.source!='carried-patch'""").fetchnumpy()
 px=np.full((len(dates),len(names)),np.nan);px[q['di'],q['ti']]=q['adj_close'];del q;c.close()
 with np.errstate(invalid='ignore',divide='ignore'):r=px[1:]/px[:-1]-1
 r=np.vstack([np.full(len(names),np.nan),r])
 D={y:g.set_index('ticker').sort_index() for y,g in d.groupby('year')};M={y:g.set_index('ticker') for y,g in m.groupby('year')}
 keys=[(u,v,w) for u in ['common','unrestricted'] for v in WINDOWS for w in [*WINDOWS,'none']]
 labels=['|'.join(z) for z in keys];K=len(keys)
 choices={};sel=[];hold=[];forecast=[]
 for y in YEARS:
  roster=np.array([idx[t] for t in D[y].index]);start=pd.Timestamp(y,1,1);end=dates.searchsorted(start)
  past={};vol={};eligible={};cor={}
  for l,months in WINDOWS.items():
   lo=dates.searchsorted(start-pd.DateOffset(months=months))
   x=r[lo:end][:,roster];valid=np.isfinite(x).all(axis=0)&(np.nanstd(x,axis=0)>0)
   local=np.flatnonzero(valid);eligible[l]=local;past[l]=x[:,local];v=annualized(past[l],252);vol[l]=v;cor[l]=matrix(past[l])
  # Predict out-of-sample volatility/rho for identical pairs across all historical windows.
  # Restrict to 10-year complete history and full realized horizon; conditional diagnostic.
  for h,months in HORIZONS.items():
   future_end=start+pd.DateOffset(months=months)
   if future_end>pd.Timestamp('2026-01-01'):continue
   hi=dates.searchsorted(future_end);f=r[end:hi][:,roster[eligible['10y']]]
   good=np.flatnonzero(np.isfinite(f).all(axis=0)&(np.nanstd(f,axis=0)>0));future=f[:,good];common=eligible['10y'][good]
   if len(common)<3:continue
   tri=np.triu_indices(len(common),1);fc=matrix(future)[tri];fv=annualized(future,252)
   for l in WINDOWS:
    loc=np.searchsorted(eligible[l],common);pc=cor[l][np.ix_(loc,loc)][tri];pv=vol[l][loc]
    forecast.append(dict(year=y,lookback=l,horizon=h,n_stocks=len(common),n_pairs=len(fc),vol_rank_ic=rankcorr(pv,fv),vol_log_rmse=np.sqrt(np.mean(np.log(pv/fv)**2)),rho_rank_ic=rankcorr(pc,fc),rho_rmse=np.sqrt(np.mean((pc-fc)**2)),rho_mae=np.mean(abs(pc-fc)),rho_threshold_false_accept=np.mean(fc[pc<=.5]>.5) if (pc<=.5).any() else np.nan))
  weights=np.zeros((K,len(roster)))
  for k,(u,v,w) in enumerate(keys):
   universe=eligible['10y'] if u=='common' else (eligible[v] if w=='none' else np.intersect1d(eligible[v],eligible[w]))
   vi=np.searchsorted(eligible[v],universe)
   order=universe[np.argsort(vol[v][vi],kind='stable')]
   selected=[];locs=[]
   for j in order:
    if w!='none':
     ci=np.searchsorted(eligible[w],j)
     if locs and np.any(cor[w][ci,locs]>.5+1e-12):continue
     locs.append(ci)
    selected.append(j)
    if len(selected)==50:break
   assert selected,(y,labels[k]);weights[k,selected]=1/len(selected)
   # Same historical sampling period as correlation constraint; controls use vol period.
   cw=v if w=='none' else w; cl=np.searchsorted(eligible[cw],selected)
   C=cor[cw][np.ix_(cl,cl)];off=C[np.triu_indices(len(selected),1)]
   if w!='none' and len(off):assert off.max()<=.5+1e-12
   sel.append(dict(year=y,strategy=labels[k],universe=u,vol_window=v,corr_window=w,eligible=len(universe),n=len(selected),mean_pair_corr=off.mean() if len(off) else np.nan,max_pair_corr=off.max() if len(off) else np.nan))
   hold.extend((labels[k],y,names[roster[j]],1/len(selected)) for j in selected)
  choices[y]=(roster,weights)
  if y%10==0:print('forecast and allocation',y,flush=True)
 pd.DataFrame(forecast).to_csv(o/'forecast.csv',index=False);pd.DataFrame(sel).to_csv(o/'selection.csv',index=False)
 pd.DataFrame(hold,columns=['strategy','year','ticker','target_weight']).to_csv(o/'holdings.csv',index=False)
 print('forecast and selection finished',flush=True)
 # Simulator matching previous annual accounting plus daily mark-to-market path.
 old=np.zeros((K,len(names)));cash=np.ones(K);ann=[];daily=[];wealth=np.ones(K)
 for y in YEARS:
  roster,W=choices[y]; panel,ratio=build_market(D[y],M[y]);assert list(panel.index)==[names[j] for j in roster]
  factors=np.ones(len(names));ri=np.array([idx[t] for t in ratio.index]);factors[ri]=ratio.values
  missing_ratio=np.ones(len(names),bool);missing_ratio[ri]=False
  missing_overnight=old[:,missing_ratio].sum(axis=1);old*=factors
  overnight=old.sum(axis=1)+cash;old/=overnight[:,None];cash/=overnight
  entry=panel.entry_ok.to_numpy();actual=panel.actual.to_numpy();exits=panel.exit_during_year.to_numpy()&entry
  target=np.zeros_like(old);target[:,roster]=W*entry
  trades=np.abs(target-old).sum(axis=1)
  exit_value=W@(np.where(exits,1+actual,0.))
  post=W@(1+actual)
  net=overnight*post*(1-.001*trades)*(1-.001*exit_value/post)
  # Daily valuation: carry last valid adjusted close during gaps, freeze after audited
  # exit mark or last-day endpoint. Missing end marks are reset to entry value at exit/end.
  days=np.flatnonzero(cal.year.to_numpy()==y); marks=px[days][:,roster].copy()
  first=panel.first_adj.to_numpy(); vf=np.divide(marks,first,out=np.ones_like(marks),where=entry[None,:]&np.isfinite(marks))
  # forward fill valid marks; invalid observations should remain NaN until ffilled.
  vf=np.where(entry[None,:],marks/np.where(entry,first,1)[None,:],1.)
  vf=pd.DataFrame(vf).ffill().fillna(1.).to_numpy()
  vf[0,:]=1.0
  for j,z in enumerate(panel.itertuples()):
   if not entry[j]:vf[:,j]=1.;continue
   if exits[j]:
    dd=pd.to_datetime(z.actual_end_day if z.end_ok else z.target_day)
    pos=max(0,min(len(days)-1,dates[days].searchsorted(dd)))
    vf[pos:,j]=1+actual[j]
   else:vf[-1,j]=1+actual[j]
  path=(vf@W.T)*(overnight*(1-.001*trades))[None,:]
  path[-1]*=(1-.001*exit_value/post)
  assert np.allclose(path[-1],net,rtol=1e-10,atol=1e-10)
  # Each year's first close incorporates overnight, trading cost. No final liquidation.
  daily_r=path/np.vstack([np.ones(K),path[:-1]])-1
  daily.append(pd.DataFrame(daily_r,index=dates[days],columns=labels))
  for k,kname in enumerate(labels):
   ann.append(dict(strategy=kname,year=y,return_10bps=net[k]-1,gross_return=overnight[k]*post[k]-1,turnover=trades[k]/2,exit_count=int((W[k,exits]>0).sum()),missing_entry_weight=W[k,~entry].sum(),missing_end_weight=W[k,panel.missing_end.to_numpy()].sum(),missing_overnight_weight=missing_overnight[k]))
  old=np.zeros_like(old);old[:,roster]=(W*(1+actual)*entry*~exits)/post[:,None]
  cash=(W@(np.where(exits|~entry,1+actual,0.)))/post
  assert np.allclose(old.sum(axis=1)+cash,1)
 annual=pd.DataFrame(ann);annual.to_csv(o/'annual.csv',index=False)
 daily=pd.concat(daily);daily.to_csv(o/'daily_returns.csv.gz',compression='gzip')
 s=pd.DataFrame(sel);summ=[]
 periods={'1981-2025':(1981,2025),'1981-1994':(1981,1994),'1995-2009':(1995,2009),'2010-2025':(2010,2025),'1995-2025':(1995,2025)}
 for k,(u,v,w) in enumerate(keys):
  label=labels[k]
  for period,(lo,hi) in periods.items():
   q=annual[(annual.strategy==label)&annual.year.between(lo,hi)];z=s[(s.strategy==label)&s.year.between(lo,hi)]
   x=daily.loc[str(lo):str(hi),label].to_numpy();dw=np.cumprod(1+x);dd=dw/np.maximum.accumulate(np.r_[1.,dw])[1:]-1
   assert np.isclose(dw[-1],np.prod(1+q.return_10bps))
   summ.append(dict(strategy=label,universe=u,vol_window=v,corr_window=w,period=period,mean_turnover=q.turnover.mean(),mean_holdings=z.n.mean(),min_holdings=z.n.min(),underfilled_years=(z.n<50).sum(),avg_eligible=z.eligible.mean(),daily_vol=np.std(x,ddof=1)*np.sqrt(252),daily_mark_max_drawdown=dd.min(),missing_end_years=(q.missing_end_weight>0).sum(),missing_entry_years=(q.missing_entry_weight>0).sum(),missing_overnight_years=(q.missing_overnight_weight>0).sum())|metrics(q.return_10bps,rf.loc[q.year],b.loc[q.year]))
 pd.DataFrame(summ).to_csv(o/'summary.csv',index=False)
 (o/'manifest.json').write_text(json.dumps(dict(price_sha256=EXPECTED,inputs={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in i.iterdir() if f.is_file()},numpy=np.__version__,pandas=pd.__version__),indent=2))
 print('done',flush=True)
if __name__=='__main__':main()

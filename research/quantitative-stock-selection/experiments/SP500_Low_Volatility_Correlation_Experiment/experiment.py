"""Run from vol_run; needs ../sharpe_run and frozen ../input prices."""
import sys,pathlib,argparse
sys.path.insert(0,'../sharpe_run')
from backtest_sharpe import *
import duckdb
def main():
 p=argparse.ArgumentParser();p.add_argument('--prices',default='../input/prices.parquet');p.add_argument('--prior',default='../sharpe_run');p.add_argument('--out',default='results');a=p.parse_args();i=pathlib.Path(a.prior)/'input';o=pathlib.Path(a.out);o.mkdir(exist_ok=True)
 d=pd.read_csv(i/'cohort.csv',low_memory=False);m=pd.read_csv(i/'first_day_marks.csv',low_memory=False);stats=pd.read_csv(i/'year_stats.csv');cal=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt']);cal['year']=cal.dt.dt.year
 cy=cal.groupby('year').agg(expected=('dt','size'),first_day=('dt','min'),last_day=('dt','max')).reset_index()
 for c in ['first_day','last_day']:cy[c]=cy[c].dt.strftime('%Y-%m-%d')
 rf=cal.groupby('year').rf.agg(lambda x:np.prod(1+x.dropna())-1);b=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
 D={y:g.set_index('ticker') for y,g in d.groupby('year')};M={y:g.set_index('ticker') for y,g in m.groupby('year')};market={y:build_market(D[y],M[y]) for y in YEARS}
 # Time scale test: past daily vol of L complete years vs next H complete years,
 # only calendar year blocks with every trading return; not conditional selection for backtest.
 z=stats.merge(cy,on='year');z=z[(z.n==z.expected)&(z.first_valid==z.first_day)&(z.last_valid==z.last_day)]
 def vol(lo,hi):
  q=z[z.year.between(lo,hi)].groupby('ticker').agg(years=('year','size'),n=('n','sum'),s=('sum_r','sum'),s2=('sum_r2','sum'))
  q=q[q.years==hi-lo+1];return np.sqrt(np.maximum((q.s2-q.s**2/q.n)/(q.n-1),0)*252)
 ts=[]
 for y in range(1981,2026):
  for l in [1,3,5,10]:
   x=vol(y-l,y-1).reindex(D[y].index).dropna()
   for h in [1,3,5]:
    if y+h-1>2025:continue
    q=pd.concat([x.rename('prior'),vol(y,y+h-1).rename('future')],axis=1,join='inner').dropna()
    ts.append(dict(year=y,lookback=l,horizon=h,n=len(q),spearman=corr(q.prior,q.future)))
 pd.DataFrame(ts).to_csv(o/'time_scale_ic.csv',index=False)
 # Daily marks matrix for eligible five-year windows. Using a per-year cache of
 # daily price matrices avoids repeatedly fetching the same Parquet rows.
 c=duckdb.connect();c.execute('set threads=4')
 c.execute("create table prices as select ticker,date::date dt,adj_close,source from read_parquet(?) where year(date)>=1970",[a.prices])
 no=pd.read_csv(i/'no_trade_days.csv',parse_dates=['date']);c.register('no',no)
 c.execute("create table valid as select p.* from prices p anti join no n on p.ticker=n.ticker and p.dt=n.date::date where p.adj_close>0 and isfinite(p.adj_close) and p.source!='carried-patch'")
 choices={};details=[];scale=[];cache={}
 for y in YEARS:
  s=select_signals(stats,cy,D[y],y,1.).sort_values('volatility',kind='stable')
  # Data from 5 previous full calendar years including preceding final close.
  for yr in range(y-6,y):
   if yr not in cache:
    q=c.execute('select dt,ticker,adj_close from valid where year(dt)=?',[yr]).df()
    cache[yr]=q.pivot(index='dt',columns='ticker',values='adj_close').reindex(pd.DatetimeIndex(cal[cal.year==yr].dt))
  for yr in list(cache):
   if yr<y-6:del cache[yr]
  px=pd.concat([cache[y-6].iloc[[-1]]]+[cache[t] for t in range(y-5,y)]).reindex(columns=s.index)
  r=px.pct_change(fill_method=None).iloc[1:];assert r.notna().all().all()
  assert np.allclose(r.std()*np.sqrt(252),s.volatility,rtol=1e-9,atol=1e-10)
  # Return sampling frequency: cumulative end-of-week or month close returns,
  # compare ranks of trailing vol, annualized 52 and 12; partial edge periods allowed.
  for name,freq,ann in [('weekly','W-FRI',52),('monthly','ME',12)]:
   rv=px.resample(freq).last().pct_change(fill_method=None).dropna();vv=rv.std()*np.sqrt(ann)
   scale.append(dict(year=y,frequency=name,n=len(vv),daily_rank_ic=corr(s.volatility,vv.reindex(s.index))))
   # also evaluate selection portfolios for weekly or monthly volatility.
   k=f'{name}_50';choices.setdefault(k,{})[y]=pd.Series(1/50,index=vv.sort_values(kind='stable').head(50).index)
  C=r.corr().to_numpy(); names=list(s.index);vv=s.volatility.to_numpy()
  for limit in [None,.8,.7,.6,.5,.4]:
   chosen=[]
   for j in range(len(names)):
    if limit is None or not chosen or (C[j,chosen]<=limit+1e-12).all():chosen.append(j)
    if len(chosen)==50:break
   k='plain_50' if limit is None else f'corr_{limit:.1f}'
   w=pd.Series(1/len(chosen),index=[names[j] for j in chosen]);choices.setdefault(k,{})[y]=w
   cm=C[np.ix_(chosen,chosen)];off=cm[np.triu_indices(len(chosen),1)]
   cov=r.iloc[:,chosen].cov().to_numpy()*252
   details.append(dict(year=y,strategy=k,n=len(chosen),eligible=len(names),threshold=limit,mean_pair_corr=off.mean() if len(off) else np.nan,max_pair_corr=off.max() if len(off) else np.nan,mean_stock_vol=vv[chosen].mean(),estimated_port_vol=np.sqrt(cov.sum()/len(chosen)**2),last_vol_rank=max(chosen)+1))
   if limit is not None:assert len(off)==0 or off.max()<=limit+1e-12
  if y%10==0:print(y,flush=True)
 pd.DataFrame(details).to_csv(o/'selection_details.csv',index=False);pd.DataFrame(scale).to_csv(o/'sampling_scale.csv',index=False)
 all_a=[];all_h=[]
 for k,ch in choices.items():
  v,w=simulate(k,ch,market,0.);all_a.append(v);all_h.append(w)
 annual=pd.concat(all_a,ignore_index=True);annual['cap_return']=annual.year.map(b);annual['risk_free']=annual.year.map(rf);annual.to_csv(o/'annual.csv',index=False);pd.concat(all_h).to_csv(o/'holdings.csv',index=False)
 summ=[]
 for k,g in annual.groupby('strategy'):
  for period,lo,hi in [('full',1976,2025),('1995-2025',1995,2025),('1976-1994',1976,1994),('1995-2009',1995,2009),('2010-2025',2010,2025)]:
   q=g[g.year.between(lo,hi)]
   summ.append(dict(strategy=k,period=period,turnover=q.one_way_turnover.mean(),missing_end_years=(q.missing_end_weight>0).sum(),missing_overnight_years=(q.missing_overnight_weight>0).sum())|metrics(q.return_10bps,q.risk_free,q.cap_return))
 pd.DataFrame(summ).to_csv(o/'summary.csv',index=False)
if __name__=='__main__':main()

"""Run from this folder: python backtest.py. Requires pandas, numpy, pyarrow."""
import pandas as pd,numpy as np
from pathlib import Path
import json,hashlib
P=pd.read_parquet('adjusted_prices.parquet').sort_index()
symbols=pd.read_csv('candidates.csv').Symbol.tolist()
assert len(symbols)==len(set(symbols))==88
dates=P.index; R=P[symbols].pct_change(fill_method=None)
mark=P[symbols].ffill(); mr=mark.pct_change(fill_method=None)
# risk-free proxy known before interval: previous published observation,
# compound quoted annual percent over calendar days (not exact bill total return).
rf0=pd.read_csv('DTB3.csv',parse_dates=['observation_date']).set_index('observation_date').DTB3
rf0=pd.to_numeric(rf0,errors='coerce').dropna()
prior=rf0.reindex(rf0.index.union(dates)).sort_index().ffill().shift(1).reindex(dates)
gap=dates.to_series().diff().dt.days.fillna(1)
rf=(1+prior/100)**(gap/365)-1
strategies=['selected_equal','selected_inverse_vol','all_equal','all_inverse_vol']
costs=[0,5,10,25]
annual={};eligibility=[];holdings=[];rejects=[]
for y in sorted(set(dates.year)):
 start=pd.Timestamp(y,1,1);i=dates.searchsorted(start)
 if i==0 or start-pd.DateOffset(years=5)<dates[0]:continue
 x5=R.iloc[dates.searchsorted(start-pd.DateOffset(years=5)):i]
 x2=R.iloc[dates.searchsorted(start-pd.DateOffset(years=2)):i]
 if len(x5)<1000 or len(x2)<400:continue
 ok=x5.notna().all()&x2.notna().all()&(x5.std()>0)&(x2.std()>0)
 v=x2.loc[:,ok].std()*np.sqrt(252)
 if not len(v):continue
 c=x5.loc[:,ok].corr()
 order=v.sort_index().sort_values(kind='stable').index
 sel=[]
 for t in order:
  if sel:
   z=c.loc[t,sel]
   if z.max()>.5+1e-12:
    rejects.append((y,t,z.idxmax(),z.max(),v[t]));continue
  sel.append(t)
  if len(sel)==50:break
 co=c.loc[sel,sel].to_numpy()[np.triu_indices(len(sel),1)]
 assert not len(co) or co.max()<=.5+1e-12
 targets=[]
 for st in strategies:
  ts=sel if st.startswith('selected') else list(v.index)
  w=pd.Series(1.,index=ts) if st.endswith('equal') else 1/v[ts]
  w=w/w.sum(); target=w.reindex(symbols,fill_value=0).to_numpy();targets.append(target)
  for t,val in w.items():holdings.append((y,dates[i],dates[i-1],st,t,val,v[t]))
 annual[y]=np.array(targets)
 eligibility.append(dict(year=y,signal_through=dates[i-1],eligible=len(v),selected=len(sel),avg_pair_corr=co.mean() if len(co) else np.nan,max_pair_corr=co.max() if len(co) else np.nan,eligible_symbols=' '.join(sorted(v.index)),selected_symbols=' '.join(sel),unavailable=' '.join(sorted(set(symbols)-set(v.index))),vol_days=len(x2),corr_days=len(x5)))
 if y%10==0:print(y,len(v),len(sel),flush=True)
E=pd.DataFrame(eligibility);E.to_csv('eligibility.csv',index=False)
H=pd.DataFrame(holdings,columns=['year','selection_date','signal_through','strategy','ticker','target_weight','annualized_vol']);H.to_csv('annual_targets.csv',index=False)
pd.DataFrame(rejects,columns=['year','ticker','blocking_ticker','correlation','vol']).to_csv('correlation_rejections.csv',index=False)
# Start on first eligible year's first trading day. All strategies have identical
# execution schedule and pre-trade marks. Weight drift is simulated daily;
# month-start target is the last annual target (inverse vol not recomputed).
start_year=min(annual)
simdates=dates[dates.year>=start_year]
n=len(symbols);S=len(strategies); K=len(costs)
w=np.zeros((S,n)); cash=np.ones(S); target=w.copy(); prev_month=None
pending=np.zeros(S,dtype=bool)
rows=[];trade_rows=[];data_issues=[]
for d in simdates:
 r=mr.loc[d].to_numpy(); valid=P.loc[d,symbols].notna().to_numpy()
 held=w>1e-14
 assert not np.any(held&~np.isfinite(r)),f'held no valuation {d}'
 rr=np.where(np.isfinite(r),r,0.)
 factors=1+w@rr
 w=w*(1+rr)/factors[:,None];cash=cash/factors
 assert np.allclose(w.sum(axis=1)+cash,1)
 month=(d.year,d.month)
 if month!=prev_month:
  if prev_month is None or d.year!=prev_month[0]:
   if d.year in annual:target=annual[d.year]
   else:target=np.zeros_like(w)
  pending[:]=True;prev_month=month
 gross_turn=np.zeros(S)
 for j,st in enumerate(strategies):
  missing_held=np.flatnonzero((w[j]>1e-14)&~valid)
  if len(missing_held):data_issues.append((d,st,'stale_held_mark',' '.join(np.array(symbols)[missing_held])))
  if pending[j]:
   required=(w[j]>1e-14)|(target[j]>1e-14)
   if (required&~valid).any():
    data_issues.append((d,st,'postponed_trade',' '.join(np.array(symbols)[required&~valid])));continue
   gross_turn[j]=np.abs(target[j]-w[j]).sum()
   w[j]=target[j];cash[j]=1-w[j].sum();pending[j]=False
   trade_rows.append((d,st,gross_turn[j],int((w[j]>0).sum())))
 for j,st in enumerate(strategies):
  for b in costs:rows.append((d,st,b,factors[j]*(1-gross_turn[j]*b/10000)-1,gross_turn[j],int((w[j]>0).sum())))
 # costs are charged on pretrade notional; targets are post-cost normalized.
D=pd.DataFrame(rows,columns=['date','strategy','cost_bps','return','gross_turnover','holdings'])
D.to_csv('daily_portfolio_returns.csv.gz',index=False,compression='gzip')
pd.DataFrame(trade_rows,columns=['date','strategy','gross_turnover','holdings']).to_csv('trades.csv',index=False)
pd.DataFrame(data_issues,columns=['date','strategy','issue','tickers']).to_csv('data_issues.csv',index=False)
B=P[['^SP500TR','SPY','RSP','^GSPC']].pct_change(fill_method=None)
B.to_csv('daily_benchmark_returns.csv.gz',compression='gzip')
# periods: longest; common with both ETF benchmarks from first complete year;
# all-88 period only if 88 eligible for all subsequent years.
last=simdates[-1]
def dateof(y):
 return simdates[simdates.year==y][0]
periods={'full':(simdates[0],last),'benchmark_common':(max(simdates[0],pd.Timestamp('2004-01-01')),last)}
periods['cap_total_return_common']=(max(simdates[0],pd.Timestamp('1989-01-01')),last)
periods['benchmark_common_through2025']=(max(simdates[0],pd.Timestamp('2004-01-01')),pd.Timestamp('2025-12-31'))
common_years=[int(y) for y in E.year if (E.loc[E.year>=y,'eligible']==88).all()]
if common_years:periods['all88_common']=(dateof(min(common_years)),last)
for decade in range((start_year//10)*10,last.year+1,10):
 periods[f'{decade}s']=(max(simdates[0],pd.Timestamp(decade,1,1)),min(last,pd.Timestamp(decade+9,12,31)))
# 2026 separate and complete-year summary.
periods['through2025']=(simdates[0],pd.Timestamp('2025-12-31'))
periods['2026_YTD']=(pd.Timestamp('2026-01-01'),last)
def metric(series,tr=None,hold=None):
 s=series.dropna()
 if not len(s):return {}
 # only contiguous coverage, benchmark before inception naturally absent.
 assert len(s)==len(series.loc[s.index[0]:s.index[-1]]),'interior missing benchmark return'
 years=(s.index[-1]-s.index[0]).days/365.25+1/252
 wealth=(1+s).cumprod()
 dd=wealth/wealth.cummax().clip(lower=1)-1
 ex=s-rf.reindex(s.index)
 return dict(start=s.index[0],end=s.index[-1],days=len(s),cagr=wealth.iloc[-1]**(1/years)-1,terminal_10000=10000*wealth.iloc[-1],vol=s.std()*np.sqrt(252),sharpe=ex.mean()/ex.std()*np.sqrt(252),max_drawdown=dd.min(),avg_holdings=hold.reindex(s.index).mean() if hold is not None else np.nan,annual_gross_turnover=tr.reindex(s.index).sum()/years if tr is not None else np.nan,annual_one_way_turnover=tr.reindex(s.index).sum()/(2*years) if tr is not None else np.nan)
out=[]
for period,(lo,hi) in periods.items():
 if lo>hi:continue
 for (st,b),g in D.groupby(['strategy','cost_bps']):
  g=g.set_index('date').loc[lo:hi]
  if len(g):out.append(dict(period=period,strategy=st,cost_bps=b,**metric(g['return'],g.gross_turnover,g.holdings)))
 for st in B:
  g=B[st].loc[lo:hi]
  if len(g.dropna()):
   # If interrupted inside its lifespan, do not silently discard.
   try:z=metric(g)
   except AssertionError:continue
   out.append(dict(period=period,strategy=st,cost_bps=0,**z))
M=pd.DataFrame(out);M.to_csv('summary.csv',index=False)
Y=[]
for (st,b),g in D.groupby(['strategy','cost_bps']):
 for y,s in g.groupby(g.date.dt.year):Y.append((y,st,b,np.prod(1+s['return'])-1,s.gross_turnover.sum(),s.holdings.mean()))
for st in B:
 for y,s in B[st].loc[simdates[0]:last].groupby(B.loc[simdates[0]:last].index.year):
  if s.notna().all():Y.append((y,st,0,np.prod(1+s)-1,np.nan,np.nan))
pd.DataFrame(Y,columns=['year','strategy','cost_bps','return','gross_turnover','avg_holdings']).to_csv('annual_returns.csv',index=False)
# Outlier audit: not suppressed; source verification beyond consistency is separate.
ext=R.stack();ext=ext[ext.abs()>.35].sort_values(key=abs,ascending=False)
ext.rename('daily_return').to_csv('large_moves.csv')
print('eligibility:',E[['year','eligible','selected']].to_string(index=False))
print('common periods',periods)
print(M[(M.cost_bps.isin([0,10]))&(M.period.isin(['full','benchmark_common','all88_common']))].to_string(index=False))
print('issues',len(data_issues),'large daily moves',len(ext))

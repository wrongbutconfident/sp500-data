"""Frozen sufficient statistics backtest. No future outcomes used in selection."""
import argparse,pathlib,json,hashlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr,ttest_1samp
YEARS=range(1976,2027)
CASH='__cash__'
FIELDS=['sharpe','total_return','low_vol','sortino']
COSTS=[0,10,25,50]
def corr(x,y):
 return float(spearmanr(x,y).statistic) if len(x)>2 and pd.Series(x).nunique()>1 and pd.Series(y).nunique()>1 else np.nan
def metrics(r,rf,b):
 r=np.asarray(r);rf=np.asarray(rf);b=np.asarray(b)
 wealth=np.cumprod(1+r); dd=wealth/np.maximum.accumulate(np.r_[1,wealth])[1:]-1;ex=r-rf
 return dict(years=len(r),cagr=wealth[-1]**(1/len(r))-1,wealth_10000=wealth[-1]*10000,mean_return=r.mean(),annual_vol=np.std(r,ddof=1),annual_excess_sharpe=ex.mean()/np.std(ex,ddof=1),annual_excess_sortino=ex.mean()/np.sqrt(np.mean(np.minimum(ex,0)**2)),year_end_max_dd=min(dd),worst_year=min(r),beat_cap=(r>b).mean())
def select_signals(stats,cal,d,y,threshold=1.):
 p=stats[stats.year.between(y-5,y-1)&stats.ticker.isin(d.index)].copy()
 p=p.merge(cal,on='year',validate='many_to_one')
 p['complete']=(p.n>=threshold*p.expected)&(p.first_valid==p.first_day)&(p.last_valid==p.last_day)
 # exactly five full calendar-year coverage blocks, no use of year y data.
 groups=p.groupby('ticker'); s=groups.agg(years=('year','nunique'),valid_years=('complete','sum'),n=('n','sum'),expected=('expected','sum'),sum_r=('sum_r','sum'),sum_r2=('sum_r2','sum'),sum_ex=('sum_ex','sum'),sum_ex2=('sum_ex2','sum'),downside2=('downside2','sum'),sum_log=('sum_log','sum'),max_r=('max_r','max'),min_r=('min_r','min'),last_year=('year','max'))
 s=s[(s.years==5)&(s.valid_years==5)].copy()
 n=s.n; s['volatility']=np.sqrt(np.maximum((s.sum_r2-s.sum_r**2/n)/(n-1),0))*np.sqrt(252)
 s['excess_vol']=np.sqrt(np.maximum((s.sum_ex2-s.sum_ex**2/n)/(n-1),0))*np.sqrt(252)
 s['sharpe']=252*s.sum_ex/n/s.excess_vol
 s['sortino']=252*s.sum_ex/n/(np.sqrt(s.downside2/n)*np.sqrt(252))
 s['total_return']=np.expm1(s.sum_log);s['low_vol']=-s.volatility
 s=s.replace([np.inf,-np.inf],np.nan).dropna(subset=FIELDS)
 assert (s.last_year<y).all()
 return s
def build_market(panel,mark):
 # Eligibility independent of this outcome table. Valid entry at first close only.
 z=panel.join(mark[['first_adj','first_carried']],how='left')
 z['entry_ok']=z.first_adj.gt(0)&~z.first_carried.fillna(True).astype(bool)
 z['end_ok']=z.status.str.startswith('ok')|(z.status.isin(['missing_or_nonpositive_start','carried_start_untradeable'])&z.end_adj.ge(0)&~z.end_carried.astype(bool))
 z['actual']=np.where(z.entry_ok&z.end_ok,z.end_adj/z.first_adj-1,0.)
 z['missing_end']=z.entry_ok&~z.end_ok
 z['proxy']=z.status.str.startswith('ok_exit_')&z.entry_ok
 assert (z.actual>=-1).all() and np.isfinite(z.actual).all()
 m=mark[mark.first_adj.gt(0)&mark.base_adj.gt(0)&~mark.first_carried&~mark.base_carried]
 return z,m.first_adj/m.base_adj
def simulate(strategy,choices,market,stress=0.):
 old=pd.Series({CASH:1.}); annual=[];hold=[]
 for y in YEARS:
  panel,ratio=market[y];w=choices[y];z=panel.loc[w.index].copy()
  miss_old=~old.index.isin(ratio.index)&(old.index!=CASH)
  missing_overnight=old[miss_old].sum(); overnight_names=';'.join(old[miss_old].index)
  factors=ratio.reindex(old.index).fillna(1.)
  old=old*factors; overnight=old.sum();old/=overnight
  target=w.where(z.entry_ok,0.); target.loc[CASH]=w[~z.entry_ok].sum()
  actual=z.actual.where(~z.missing_end,stress)
  end=(w*(1+actual));exitmask=z.exit_during_year&z.entry_ok
  exit_value=end[exitmask].sum()
  end_cash=end[exitmask|~z.entry_ok].sum()
  ending=end[~exitmask&z.entry_ok].copy();ending.loc[CASH]=end_cash
  post=ending.sum(); assert post>0 and np.isclose(target.sum(),1)
  trades=target.subtract(old,fill_value=0).drop(CASH,errors='ignore').abs().sum()
  factors_total=overnight*post;old=ending/post
  rec=dict(strategy=strategy,year=y,stress_end=stress,n_selected=len(w),gross_return=factors_total-1,overnight_return=overnight-1,gross_rebalance_notional=trades,one_way_turnover=trades/2,exit_notional=exit_value,exit_count=int(exitmask.sum()),proxy_count=int(z.proxy.sum()),missing_entry_weight=w[~z.entry_ok].sum(),missing_end_weight=w[z.missing_end].sum(),missing_overnight_weight=missing_overnight,missing_overnight_tickers=overnight_names)
  for c in COSTS:rec[f'return_{c}bps']=factors_total*(1-c/10000*trades)*(1-c/10000*exit_value/post)-1
  annual.append(rec)
  hh=pd.DataFrame(dict(strategy=strategy,year=y,stress_end=stress,ticker=w.index,target_weight=w.values,entry_ok=z.entry_ok.values,missing_end=z.missing_end.values,return_status=z.status.values,exit_during_year=z.exit_during_year.values,proxy=z.proxy.values,realized_return=actual.values))
  hold.append(hh)
 return pd.DataFrame(annual),pd.concat(hold,ignore_index=True)
def decile_weights(s,field,k):
 # best is D10; fractional ties share boundary proportionally.
 x=s[field];lo=x.rank(method='min')-1;hi=x.rank(method='max');n=len(x)
 w=(np.minimum(hi,k*n/10)-np.maximum(lo,(k-1)*n/10)).clip(lower=0)/(hi-lo)/(n/10)
 return w[w>0]
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',default='input');p.add_argument('--output',default='results');p.add_argument('--coverage',type=float,default=1.);a=p.parse_args();i=pathlib.Path(a.input);o=pathlib.Path(a.output);o.mkdir(exist_ok=True)
 d=pd.read_csv(i/'cohort.csv',low_memory=False);m=pd.read_csv(i/'first_day_marks.csv',low_memory=False);stats=pd.read_csv(i/'year_stats.csv')
 cal=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt']);cal['year']=cal.dt.dt.year
 cy=cal.groupby('year').agg(expected=('dt','size'),first_day=('dt','min'),last_day=('dt','max')).reset_index()
 for c in ['first_day','last_day']:cy[c]=cy[c].dt.strftime('%Y-%m-%d')
 rf=cal.groupby('year').rf.agg(lambda x:np.prod(1+x.dropna())-1)
 b=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
 D={y:g.set_index('ticker') for y,g in d.groupby('year')};M={y:g.set_index('ticker') for y,g in m.groupby('year')}
 market={y:build_market(D[y],M[y]) for y in YEARS}
 choices={};signals=[];elig=[];ics=[];persist=[]
 prev=None
 for y in YEARS:
  s=select_signals(stats,cy,D[y],y,a.coverage);assert len(s)>=50,(y,len(s))
  elig.append(dict(year=y,roster=len(D[y]),eligible=len(s),coverage=a.coverage))
  signals.append(s.reset_index().assign(year=y))
  def add(k,w):choices.setdefault(k,{})[y]=w
  add('EW500',pd.Series(1/len(D[y]),index=D[y].index));add('eligible_EW',pd.Series(1/len(s),index=s.index))
  for f in FIELDS:
   sel=s.sort_values([f],ascending=False,kind='stable').head(50);add(f+'_50',pd.Series(1/50,index=sel.index))
   for k in range(1,11):add(f+'_D'+str(k),decile_weights(s,f,k))
   z=s[[f]].join(D[y].annual_return).dropna()
   ics.append(dict(year=y,signal=f,n=len(z),forward_rank_ic=corr(z[f],z.annual_return)))
   if prev is not None:
    u=s[[f]].join(prev[[f]],rsuffix='_prior',how='inner')
    persist.append(dict(year=y,signal=f,overlap=len(u),rank_correlation=corr(u[f],u[f+'_prior'])))
  prev=s
 pd.concat(signals).to_csv(o/'signals.csv',index=False);pd.DataFrame(elig).to_csv(o/'eligibility.csv',index=False);pd.DataFrame(ics).to_csv(o/'forward_rank_ic.csv',index=False);pd.DataFrame(persist).to_csv(o/'signal_persistence.csv',index=False)
 aa=[];hh=[]
 for strategy,ch in choices.items():
  for stress in ([0.,-1.] if '_50' in strategy or strategy in ['EW500','eligible_EW'] else [0.]):
   v,w=simulate(strategy,ch,market,stress);aa.append(v);hh.append(w)
 annual=pd.concat(aa,ignore_index=True);holds=pd.concat(hh,ignore_index=True);annual['risk_free']=annual.year.map(rf);annual['cap_return']=annual.year.map(b)
 annual.to_csv(o/'annual_results.csv',index=False);holds.to_csv(o/'holdings_audit.csv',index=False)
 periods={'1976-2025':(1976,2025),'1995-2025':(1995,2025),'1976-1979':(1976,1979),'1980-1989':(1980,1989),'1990-1999':(1990,1999),'2000-2009':(2000,2009),'2010-2019':(2010,2019),'2020-2025':(2020,2025)}
 summ=[];spread=[]
 for period,(lo,hi) in periods.items():
  q=annual[annual.year.between(lo,hi)]
  for (k,stress),g in q.groupby(['strategy','stress_end']):
   for bp in COSTS:
    summ.append(dict(strategy=k,stress_end=stress,bps=bp,period=period,avg_turnover=g.one_way_turnover.mean(),exit_count=g.exit_count.sum(),proxy_count=g.proxy_count.sum(),missing_entry_years=(g.missing_entry_weight>0).sum(),missing_end_years=(g.missing_end_weight>0).sum(),missing_overnight_years=(g.missing_overnight_weight>0).sum())|metrics(g[f'return_{bp}bps'],g.risk_free,g.cap_return))
  bb=b.loc[lo:hi];summ.append(dict(strategy='SP500_cap',stress_end=0,bps=0,period=period)|metrics(bb,rf.loc[lo:hi],bb))
  for f in FIELDS:
   p=q[(q.stress_end==0)&q.strategy.str.startswith(f+'_D')].pivot(index='year',columns='strategy',values='return_10bps');delta=p[f+'_D10']-p[f+'_D1']
   spread.append(dict(period=period,signal=f,mean_top_bottom_spread=delta.mean(),win_rate=(delta>0).mean(),paired_t_p=ttest_1samp(delta,0).pvalue,decile_cagr_rank_correlation=corr(range(1,11),[(1+p[f+'_D'+str(k)]).prod()**(1/len(p))-1 for k in range(1,11)])))
 pd.DataFrame(summ).to_csv(o/'summary.csv',index=False);pd.DataFrame(spread).to_csv(o/'decile_spreads.csv',index=False)
 ic=pd.DataFrame(ics);ic['decade']=ic.year//10*10;ic[ic.year<2026].groupby(['signal','decade']).forward_rank_ic.agg(['mean','std','count']).to_csv(o/'decade_forward_ic.csv')
 ps=pd.DataFrame(persist);ps['decade']=ps.year//10*10;ps[ps.year<2026].groupby(['signal','decade']).rank_correlation.agg(['mean','std','count']).to_csv(o/'decade_rank_persistence.csv')
 holds[~holds.entry_ok|holds.missing_end|holds.proxy].to_csv(o/'exceptions.csv',index=False)
 (o/'manifest.json').write_text(json.dumps({'coverage':a.coverage,'input_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in i.iterdir() if f.is_file()},'numpy':np.__version__,'pandas':pd.__version__},indent=2))
if __name__=='__main__':main()

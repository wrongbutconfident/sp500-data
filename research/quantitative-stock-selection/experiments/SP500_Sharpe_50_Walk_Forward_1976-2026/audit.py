"""Post-run independent audit and concise tables."""
import pathlib,hashlib,json
import pandas as pd,numpy as np
from backtest_sharpe import select_signals,decile_weights,YEARS,FIELDS
i=pathlib.Path('input');o=pathlib.Path('results')
s=pd.read_csv(o/'signals.csv');d=pd.read_csv(i/'cohort.csv');z=pd.read_csv(i/'year_stats.csv');c=pd.read_csv(i/'calendar_rf.csv',parse_dates=['dt','prev_dt','rate_date'])
assert (s.n==s.expected).all() and (s.last_year==s.year-1).all()
assert len(s.merge(d[['ticker','year']],on=['ticker','year'],validate='one_to_one'))==len(s)
assert (c.loc[c.rf.notna(),'rate_date']<c.loc[c.rf.notna(),'prev_dt']).all()
cal=c.assign(year=c.dt.dt.year).groupby('year').agg(expected=('dt','size'),first_day=('dt','min'),last_day=('dt','max')).reset_index()
for k in ['first_day','last_day']:cal[k]=cal[k].dt.strftime('%Y-%m-%d')
# Perturb later stats and confirm the historical signal is unaffected.
for y in [1976,1995,2026]:
 roster=d[d.year==y].set_index('ticker');orig=select_signals(z,cal,roster,y)
 changed=z.copy();changed.loc[changed.year>=y,'sum_ex']=100000
 pd.testing.assert_frame_equal(orig,select_signals(changed,cal,roster,y))
 for f in FIELDS:
  w=pd.concat([decile_weights(orig,f,k) for k in range(1,11)],axis=1).fillna(0)
  assert np.allclose(w.sum(),1) and np.allclose(w.sum(axis=1),10/len(orig))
# Check primary membership and full allocation.
h=pd.read_csv(o/'holdings_audit.csv',low_memory=False)
assert np.allclose(h.groupby(['strategy','year','stress_end']).target_weight.sum(),1)
assert len(h.merge(d[['ticker','year']],on=['ticker','year'],validate='many_to_one'))==len(h)
primary=h[(h.stress_end==0)&h.strategy.str.endswith('_50')].copy()
assert (primary.groupby(['strategy','year']).size()==50).all()
primary=primary.merge(s,on=['year','ticker'],validate='many_to_one')
for f in FIELDS:
 sel=primary[primary.strategy==f+'_50']
 for y,g in sel.groupby('year'):
  expected=s[s.year==y].sort_values(f,ascending=False,kind='stable').head(50).ticker
  assert set(g.ticker)==set(expected)
no=pd.read_csv(i/'no_trade_days.csv',parse_dates=['date']);no['year']=no.date.dt.year
n=no.groupby(['ticker','year']).size().rename('flagged_no_trade_days')
primary=primary.merge(n,on=['ticker','year'],how='left');primary.flagged_no_trade_days=primary.flagged_no_trade_days.fillna(0).astype(int)
primary.to_csv(o/'top50_signals_holdings.csv',index=False)
primary[(primary.max_r>1)|(primary.min_r<-.9)].to_csv(o/'extreme_signal_selected.csv',index=False)
primary[primary.flagged_no_trade_days>0].to_csv(o/'suspension_flagged_holdings.csv',index=False)
a=pd.read_csv(o/'annual_results.csv');a=a[(a.stress_end==0)&(a.year<2026)]
a['overnight_stress_return']=(1+a.return_10bps)*(1-a.missing_overnight_weight/(1+a.overnight_return))-1
a.groupby('strategy').agg(base_cagr=('return_10bps',lambda x:np.prod(1+x)**(1/len(x))-1),overnight_stress_cagr=('overnight_stress_return',lambda x:np.prod(1+x)**(1/len(x))-1),max_missing_overnight_weight=('missing_overnight_weight','max')).to_csv(o/'overnight_stress.csv')
print('PASS: full coverage, date lag, future perturbation, membership, fractional deciles, allocations and top50 ranking')
print('suspension flagged selected observations',len(primary[primary.flagged_no_trade_days>0]))

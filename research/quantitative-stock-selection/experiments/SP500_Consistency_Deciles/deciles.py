from backtest import *
from scipy.stats import spearmanr, ttest_1samp
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
i=pathlib.Path('input'); o=pathlib.Path('decile_results'); o.mkdir(exist_ok=True)
d,m,h,b=read_inputs(i); D={y:g.set_index('ticker') for y,g in d.groupby('year')}; M={y:g.set_index('ticker') for y,g in m.groupby('year')}
annual=[]; holdings=[]; signals=[]; ic=[]
for window,w in [('10yr',10)]:
    choices={k:{} for k in range(1,12)}
    for y in YEARS:
        s=scores(h,D[y].index,y,w).sort_values(['frequency','ticker']).reset_index(drop=True)
        # Equal-count groups; fractional allocation across boundaries preserves exact ties.
        n=len(s); s['lo']=s.frequency.rank(method='min')-1; s['hi']=s.frequency.rank(method='max')
        for k in range(1,12):
            t=s.copy(); t['weight']=1/n if k==11 else (np.minimum(t.hi,k*n/10)-np.maximum(t.lo,(k-1)*n/10)).clip(lower=0)/(t.hi-t.lo)/(n/10)
            t=t[t.weight>0].copy(); t['eligible_count']=n; choices[k][y]=t
        z=s.merge(d[d.year==y][['ticker','annual_return']],on='ticker'); valid=z.dropna(subset=['annual_return']); ic.append(dict(window=window,year=y,n=len(valid),spearman=spearmanr(valid.frequency,valid.annual_return).statistic))
        signals.append(s.assign(year=y,window=window))
    for k,ch in choices.items():
        aa,hh=simulate(ch,D,M,'first_close',0.,f'{window}_D{k}',window,k,'equal'); annual.extend(aa); holdings.extend(hh)
a=pd.DataFrame(annual); a['cap_return']=a.year.map(b); a.to_csv(o/'annual.csv',index=False); pd.DataFrame(holdings).to_csv(o/'holdings.csv',index=False); pd.concat(signals).to_csv(o/'signals.csv',index=False); pd.DataFrame(ic).to_csv(o/'rank_correlations.csv',index=False)
summary=[]; spreads=[]
for window,g in a.groupby('window'):
 for period,lo,hi in [('full',1995,2025),('early',1995,2004),('middle',2005,2014),('late',2015,2025),('full_window',2001,2025)]:
  p=g[g.year.between(lo,hi)].pivot(index='year',columns='portfolio_size',values='return_10bps'); spread=p[10]-p[1]; test=ttest_1samp(spread,0); spreads.append(dict(window=window,period=period,mean_spread=spread.mean(),positive_fraction=(spread>0).mean(),p_value=test.pvalue,decile_cagr_spearman=spearmanr(range(1,11),[(1+p[k]).prod()**(1/len(p))-1 for k in range(1,11)]).statistic))
  for k in p:
   summary.append(dict(window=window,period=period,decile=k,**metrics(p[k],b.loc[p.index]),mean_return=p[k].mean()))
pd.DataFrame(summary).to_csv(o/'summary.csv',index=False); pd.DataFrame(spreads).to_csv(o/'spreads.csv',index=False)

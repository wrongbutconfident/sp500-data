"""Annual S&P 500 consistency walk-forward. Run python backtest.py from bundle.
No external data fetch; frozen inputs and optional extraction script included.
"""
import argparse, pathlib, hashlib, json
import pandas as pd
import numpy as np
WINDOWS={'expanding':None,'10yr':10,'20yr':20,'30yr':30}
COSTS=[0,10,25,50]
YEARS=range(1995,2027)
CASH='__CASH__'
def read_inputs(i):
    d=pd.read_csv(i/'cohort.csv',low_memory=False)
    assert not d.duplicated(['year','ticker']).any()
    assert ((d.annual_return.dropna()>=-1)&np.isfinite(d.annual_return.dropna())).all()
    assert d.year.min()==1971 and d.year.max()==2026
    m=pd.read_csv(i/'first_day_marks.csv',low_memory=False)
    assert not m.duplicated(['year','ticker']).any()
    h=d[d.annual_return.notna()].copy()
    h['rank']=h.groupby('year').annual_return.rank(method='average',ascending=False)
    h['n']=h.groupby('year').annual_return.transform('size')
    h['percentile']=100*(h.n-h['rank'])/(h.n-1)
    h['above']=h.percentile>50
    assert np.allclose(h.groupby('year').percentile.mean(),50)
    b=pd.read_csv(i/'cap_weighted_total_return.csv').set_index('year').annual_return
    assert list(b.index)==list(YEARS)
    return d,m,h,b
def scores(h, roster, y, window):
    lower=1971 if window is None else max(1971,y-window)
    p=h[(h.year>=lower)&(h.year<y)&h.ticker.isin(roster)]
    assert p.empty or p.year.max()<y
    s=p.groupby('ticker').agg(observations=('year','size'),wins=('above','sum'),mean_percentile=('percentile','mean'),first_observation=('year','min'),last_observation=('year','max')).reset_index()
    s=s[s.observations>=10].copy()
    s['frequency']=s.wins/s.observations
    return s.sort_values(['frequency','observations','mean_percentile','ticker'],ascending=[False,False,False,True],kind='stable').reset_index(drop=True)
def marks_valid(x, field):
    return pd.notna(x[field+'_adj']) and x[field+'_adj']>0 and not bool(x[field+'_carried'])
def simulate(choices, d, m, mode, missing_end, strategy, window, count, weighting):
    previous={CASH:1.0}; annual=[]; holdings=[]
    for y in YEARS:
        panel=d[y]; mark=m[y]; choice=choices[y]
        old=previous.copy(); missing_overnight=0.; missing_overnight_names=[]
        if mode=='first_close':
            for t,w in old.items():
                if t==CASH: continue
                if t in mark.index and marks_valid(mark.loc[t],'first') and marks_valid(mark.loc[t],'base'):
                    z=mark.loc[t]; old[t]=w*z.first_adj/z.base_adj
                else:
                    missing_overnight+=w; missing_overnight_names.append(t)
        overnight=sum(old.values())
        old={t:w/overnight for t,w in old.items()}
        target={CASH:0.}; ending={CASH:0.}; trade_info=[]
        gross_exit=0.; exit_count=0; proxy_count=0; missing_start_weight=0.; missing_end_weight=0.; missing_end_names=[]; missing_start_names=[]
        for row in choice.itertuples(index=False):
            t=row.ticker; w=row.weight; z=panel.loc[t]
            if mode=='first_close':
                entry_ok=t in mark.index and marks_valid(mark.loc[t],'first')
                start=mark.loc[t].first_adj if entry_ok else np.nan
            else:
                entry_ok=pd.notna(z.start_adj) and z.start_adj>0 and not bool(z.start_carried)
                start=z.start_adj
            # No realized return/status/exit information used for ranking or entry eligibility.
            if not entry_ok:
                target[CASH]+=w; ending[CASH]+=w
                missing_start_weight+=w; missing_start_names.append(t)
                actual=0.; status='untradeable_entry_cash'
            else:
                target[t]=w
                # Exit proceeds/end-mark inherited from audited study. First-close mode
                # can recover a valid end mark when prior close was unavailable.
                end_ok=str(z.status).startswith('ok')
                if mode=='first_close' and z.status in ('missing_or_nonpositive_start','carried_start_untradeable'):
                    end_ok=pd.notna(z.end_adj) and z.end_adj>=0 and not bool(z.end_carried)
                if end_ok:
                    actual=z.end_adj/start-1; status=z.status
                    if not str(z.status).startswith('ok'): status='recovered_valid_end_first_close'
                    if z.status.startswith('ok_exit_'): proxy_count+=1
                else:
                    actual=missing_end; status='unresolved_end_assumption'
                    missing_end_weight+=w; missing_end_names.append(t)
                value=w*(1+actual)
                if z.exit_during_year:
                    ending[CASH]+=value; gross_exit+=value; exit_count+=1
                else: ending[t]=value
            trade_info.append(dict(strategy=strategy,window=window,portfolio_size=count,weighting=weighting,execution=mode,missing_end_assumption=missing_end,year=y,ticker=t,target_weight=w,invested_weight=w if entry_ok else 0.,entry_adj=start,realized_return=actual,return_status=status,source_status=z.status,exit_during_year=z.exit_during_year,observations=row.observations,wins=row.wins,frequency=row.frequency,mean_percentile=row.mean_percentile,first_observation=row.first_observation,last_observation=row.last_observation))
        assert np.isclose(sum(target.values()),1)
        gross_trade=sum(abs(target.get(t,0)-old.get(t,0)) for t in set(target)|set(old) if t!=CASH)
        post=sum(ending.values()); assert post>0
        previous={t:x/post for t,x in ending.items()}
        gross_factor=overnight*post
        # Cost applied proportionally at rebalance and at year-end for exit-sale
        # notional, using gross ending wealth. No taxes, cash earns zero.
        rec=dict(strategy=strategy,window=window,portfolio_size=count,weighting=weighting,execution=mode,missing_end_assumption=missing_end,year=y,provisional=y==2026,n_selected=len(choice),n_eligible=int(choice.eligible_count.iloc[0]),gross_return=gross_factor-1,overnight_return=overnight-1,post_trade_return=post-1,gross_rebalance_notional=gross_trade,one_way_turnover=gross_trade/2,gross_exit_notional=gross_exit,exit_count=exit_count,exit_proxy_count=proxy_count,missing_start_weight=missing_start_weight,missing_end_weight=missing_end_weight,missing_overnight_weight=missing_overnight,missing_start_tickers=';'.join(missing_start_names),missing_end_tickers=';'.join(missing_end_names),missing_overnight_tickers=';'.join(missing_overnight_names))
        for bp in COSTS:
            c=bp/10000
            rec[f'return_{bp}bps']=gross_factor*(1-c*gross_trade)*(1-c*gross_exit/post)-1
        annual.append(rec); holdings.extend(trade_info)
    return annual,holdings
def metrics(r,bench):
    r=pd.Series(r,dtype=float); bench=pd.Series(bench,dtype=float)
    v=(1+r).cumprod(); dd=v/np.maximum.accumulate(np.r_[1.,v.values])[1:]-1
    excess=r-bench
    return dict(years=len(r),cagr=v.iloc[-1]**(1/len(r))-1,terminal_wealth_10000=v.iloc[-1]*10000,annual_volatility=r.std(ddof=1),annual_end_max_drawdown=dd.min(),worst_year=r.min(),best_year=r.max(),positive_year_fraction=(r>0).mean(),beat_cap_fraction=(r>bench).mean(),mean_annual_excess=excess.mean(),tracking_error=excess.std(ddof=1),information_ratio=excess.mean()/excess.std(ddof=1) if excess.std(ddof=1)>0 else np.nan,correlation_cap=r.corr(bench))
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='input');p.add_argument('--output',default='results');a=p.parse_args()
    i=pathlib.Path(a.input); o=pathlib.Path(a.output);o.mkdir(exist_ok=True,parents=True)
    d,m,h,b=read_inputs(i); D={y:g.set_index('ticker') for y,g in d.groupby('year')}; M={y:g.set_index('ticker') for y,g in m.groupby('year')}
    choices={}; all_a=[]; all_h=[]; selection_audit=[]
    for window,w in WINDOWS.items():
        for y in YEARS:
            s=scores(h,D[y].index,y,w)
            selection_audit.append(dict(year=y,window=window,lookback_start=1971 if w is None else max(1971,y-w),lookback_end=y-1,roster=len(D[y]),eligible=len(s),min_selected_score=s.frequency.iloc[min(49,len(s)-1)] if len(s) else np.nan))
            for n in [15,50]:
                assert len(s)>=n,(window,y,len(s))
                for weighting in ['equal','linear']:
                    t=s.head(n).copy();t['eligible_count']=len(s)
                    t['weight']=1/n if weighting=='equal' else t.frequency/t.frequency.sum()
                    choices.setdefault((window,n,weighting),{})[y]=t
    for y in YEARS:
        t=pd.DataFrame({'ticker':D[y].index}); t['weight']=1/len(t);t['eligible_count']=len(t)
        for col in ['observations','wins','frequency','mean_percentile','first_observation','last_observation']:t[col]=np.nan
        choices.setdefault(('benchmark',0,'equal'),{})[y]=t
    for (w,n,weight),ch in choices.items():
        strat='EW500_annual' if n==0 else f'{w}_top{n}_{weight}'
        for execution in ['first_close','prior_close_idealized']:
            for missing in [0.,-1.]:
                aa,hh=simulate(ch,D,M,execution,missing,strat,w,n,weight); all_a.extend(aa);all_h.extend(hh)
    annual=pd.DataFrame(all_a); holdings=pd.DataFrame(all_h)
    annual['cap_return']=annual.year.map(b)
    annual.to_csv(o/'annual_results.csv',index=False)
    holdings.to_csv(o/'holdings_audit.csv',index=False)
    pd.DataFrame(selection_audit).to_csv(o/'eligibility.csv',index=False)
    keys=['strategy','window','portfolio_size','weighting','execution','missing_end_assumption']
    periods={'1995-2025':(1995,2025),'2001-2025':(2001,2025),'1995-2004':(1995,2004),'2005-2014':(2005,2014),'2015-2025':(2015,2025)}
    summaries=[]
    for k,g in annual.groupby(keys):
        g=g.sort_values('year')
        for period,(lo,hi) in periods.items():
            sub=g[g.year.between(lo,hi)]
            for bp in COSTS:
                result=metrics(sub[f'return_{bp}bps'].reset_index(drop=True),sub.cap_return.reset_index(drop=True))
                summaries.append(dict(zip(keys,k))|dict(period=period,cost_bps=bp,avg_gross_rebalance_notional=sub.gross_rebalance_notional.mean(),avg_one_way_turnover=sub.one_way_turnover.mean(),avg_gross_exit_notional=sub.gross_exit_notional.mean(),exit_count=sub.exit_count.sum(),proxy_count=sub.exit_proxy_count.sum(),missing_end_years=(sub.missing_end_weight>0).sum(),missing_entry_years=(sub.missing_start_weight>0).sum(),missing_overnight_years=(sub.missing_overnight_weight>0).sum())|result)
    for period,(lo,hi) in periods.items():
        br=b.loc[lo:hi].reset_index(drop=True)
        summaries.append(dict(strategy='SP500_cap_total_return',window='benchmark',portfolio_size=0,weighting='cap',execution='published_index',missing_end_assumption=0,period=period,cost_bps=0)|metrics(br,br))
    summary=pd.DataFrame(summaries); summary.to_csv(o/'performance_summary.csv',index=False)
    sel=annual[(annual.execution=='first_close')&(annual.missing_end_assumption==0)].copy()
    sel['wealth_10000']=sel.groupby('strategy')['return_10bps'].transform(lambda x:(1+x).cumprod()*10000)
    sel[['strategy','year','return_10bps','gross_return','one_way_turnover','wealth_10000','cap_return']].to_csv(o/'primary_annual.csv',index=False)
    missing=holdings[holdings.return_status.isin(['unresolved_end_assumption','untradeable_entry_cash'])].copy()
    missing.to_csv(o/'missing_holdings.csv',index=False)
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in i.iterdir() if f.is_file()}
    (o/'run_manifest.json').write_text(json.dumps({'input_sha256':hashes,'pandas':pd.__version__,'numpy':np.__version__},indent=2))
if __name__=='__main__': main()

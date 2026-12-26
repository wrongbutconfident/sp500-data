"""Run without network access using frozen inputs; all outputs are regenerated."""
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from regime import online, retrospective, calibrate, synthetic
ROOT=Path(__file__).resolve().parent
I=ROOT/'inputs'; O=ROOT/'results'; O.mkdir(exist_ok=True)
CUTOFF='2026-11-30' # last complete month in frozen price release
CONFIG={'monthly':dict(n=600,min_size=12),'annual':dict(n=50,min_size=4)}
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonout(name,obj): (O/name).write_text(json.dumps(obj,indent=2,default=str)+'\n')
def load():
    expected=json.loads((I/'sha256.json').read_text())
    for name,sha in expected.items():
        if digest(I/name)!=sha: raise ValueError(f'Input hash mismatch: {name}')
    p=pd.read_csv(I/'msft_daily.csv',parse_dates=['date']).set_index('date').sort_index()
    m=pd.read_csv(I/'market_daily.csv',parse_dates=['date']).set_index('date').sort_index()
    f=pd.read_csv(I/'fundamentals.csv',parse_dates=['filing_date'])
    assert p.index.is_unique and m.index.is_unique and f.fy.is_unique
    assert (p[['close','adj_close']]>0).all().all()
    assert (f.filing_date>pd.to_datetime(f.fy.astype(str)+'-06-30')).all()
    # Convert old per-share quantities to the end-of-history split unit. 
    f['eps']=f.eps_reported/f.split_factor
    f['shares_m']=f.shares_m_reported*f.split_factor
    f['revenue_ps']=f.revenue_m/f.shares_m
    f['ocf_ps']=f.ocf_m/f.shares_m
    f['fcf_ps']=(f.ocf_m-f.capex_m)/f.shares_m
    f['period_end']=pd.to_datetime(f.fy.astype(str)+'-06-30')
    # Negative economics stay in raw dataset; log series is missing, not implicitly imputed.
    price=p.loc[:CUTOFF,['close','adj_close']].resample('ME').last()
    price['trading_date']=p.loc[:CUTOFF].index.to_series().resample('ME').last()
    # Exclude IPO stub from monthly return sample, retain month-end level.
    market=m.loc[:CUTOFF,['cap','equal']].apply(lambda u:(1+u).resample('ME').prod(min_count=1)-1)
    market=market.where(m.loc[:CUTOFF,['cap','equal']].resample('ME').count()==m.loc[:CUTOFF,['cap','equal']].resample('ME').size().to_numpy()[:,None])
    market.columns=['market_cap_return','market_equal_return']
    price=price.join(market)
    for name in ['cap','equal']:
        ret=price['market_'+name+'_return']; price['market_'+name+'_index']=(1+ret).cumprod()
    # Strictly later month close than filing date, conservative even for after-hours filings.
    left=price.reset_index(); right=f.sort_values('filing_date')
    monthly=pd.merge_asof(left,right,left_on='trading_date',right_on='filing_date',direction='backward',allow_exact_matches=False).set_index('date')
    monthly['pe']=monthly.close/monthly.eps.where(monthly.eps>0)
    monthly['price_to_revenue']=monthly.close/monthly.revenue_ps.where(monthly.revenue_ps>0)
    # Native filing cadence: sample the first month-end strictly after each filing.
    annual=monthly[monthly.fy.notna() & monthly.fy.ne(monthly.fy.shift())].copy()
    return p,monthly,annual

def logseries(s): return np.log(s.where(s>0))
def analyze(s,name,kind,threshold):
    z=logseries(s).dropna()
    if len(z)<2: return [],[],[]
    # In this pilot inputs form continuous native periods; fail instead of bridging gaps.
    dates=z.index.to_period('M' if kind=='monthly' else 'Y')
    assert np.all(np.diff(dates.asi8)==1),name
    x=z.diff().dropna().to_numpy(); d=z.index[1:]
    min_size=CONFIG[kind]['min_size']; units=12 if kind=='monthly' else 1
    events,mean,starts=online(x,min_size,threshold)
    off=retrospective(x,min_size,threshold)
    out=[]
    for e in events:
        out.append(dict(series=name,frequency=kind,method='online',boundary=str(d[e['boundary']].date()),alarm=str(d[e['alarm']].date()),delay_observations=e['alarm']-e['boundary'],score=e['score']))
    for k in off:out.append(dict(series=name,frequency=kind,method='retrospective',boundary=str(d[k].date()),alarm=None,delay_observations=None,score=None))
    history=pd.DataFrame({'series':name,'date':d,'log_increment':x,'online_log_growth':mean*units,'online_start':d[starts]})
    # Forecast cumulative log changes at disjoint and overlapping origins; same sample across methods.
    forecasts=[]
    a=pd.Series(x,index=d)
    for years in [1,3,5]:
        h=years*units
        candidates={'online':mean,'expanding':a.expanding().mean().to_numpy(),'zero':np.zeros(len(x))}
        for n in [3,5,10]: candidates[f'rolling{n}y']=a.rolling(n*units).mean().to_numpy()
        for t in range(len(x)-h):
            if t+1<max(10*units,min_size*2):continue
            actual=x[t+1:t+1+h].sum()
            for method,values in candidates.items():
                pred=values[t]*h
                if np.isfinite(pred): forecasts.append(dict(series=name,frequency=kind,date=str(d[t].date()),horizon_years=years,method=method,prediction=pred,actual=actual,error=pred-actual))
    return out,history,forecasts

def cluster(monthly,events):
    # Causal drawdown state; first threshold crossing from below, multiple crossings
    # separated by full recovery to new high. Compare alert months to prior-12-month crossings.
    output=[]; markers=[]
    for benchmark in ['cap','equal']:
        val=monthly['market_'+benchmark+'_index'].dropna()
        dd=val/val.cummax()-1
        for cut in [.10,.20]:
            armed=True; starts=[]
            for t,v in dd.items():
                if v>=-1e-12: armed=True
                if armed and v<=-cut:starts.append(t);armed=False
            for t in starts:markers.append(dict(benchmark=benchmark,threshold=cut,date=t.date()))
            for series in ['close','adj_close','market_relative_tr']:
                for method in ['online','retrospective']:
                    ev=[pd.Timestamp(e['alarm'] if method=='online' else e['boundary']) for e in events if e['series']==series and e['method']==method]
                    # Evaluate only periods when the detector could have alarmed (and benchmark exists).
                    available=monthly[series].dropna().index
                    idx=dd.index[dd.index>=available[2*CONFIG['monthly']['min_size']]]
                    if not len(idx):continue
                    event=idx.isin(ev); shock=np.zeros(len(idx),bool)
                    for t in starts:
                        distance=idx.to_period('M').asi8-t.to_period('M').ordinal
                        shock|=(distance>=0)&(distance<=12) if method=='online' else abs(distance)<=6
                    n=int(event.sum()); hits=int((event&shock).sum())
                    # Circular shift keeps spacing; null requires stationarity, only descriptive.
                    distribution=np.array([(np.roll(event,k)&shock).sum() for k in range(len(idx))])
                    output.append(dict(benchmark=benchmark,threshold=cut,series=series,method=method,months=len(idx),event_count=n,disturbance_months=int(shock.sum()),hits=hits,base_rate=shock.mean(),hit_rate=hits/n if n else np.nan,shift_p=(distribution>=hits).mean() if n else np.nan))
    return pd.DataFrame(output),pd.DataFrame(markers)

def main():
    p,m,a=load()
    thresholds={key:calibrate(**v) for key,v in CONFIG.items()}
    jsonout('config.json',dict(cutoff=CUTOFF,calibration=CONFIG,thresholds=thresholds,calibration_seed=9871,calibration_reps=250,synthetic_seed=120,synthetic_reps=200,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__)))
    # Price benchmark relative: total return minus total return (not beta residual).
    m['market_relative_tr']=m.adj_close/m.market_cap_index
    events=[]; histories=[]; forecasts=[]
    for kind,frame,cols in [('monthly',m,['close','adj_close','market_relative_tr','pe']),('annual',a,['close','adj_close','eps','revenue_ps','ocf_ps','fcf_ps','pe','price_to_revenue'])]:
        for col in cols:
            name=col if kind=='monthly' else 'annual_'+col
            ev,h,fc=analyze(frame[col],name,kind,thresholds[kind]); events+=ev;histories.append(h);forecasts+=fc
    pd.DataFrame(events).to_csv(O/'change_points.csv',index=False)
    pd.concat(histories).to_csv(O/'causal_history.csv',index=False)
    c,markers=cluster(m,events);c.to_csv(O/'clustering.csv',index=False);markers.to_csv(O/'market_crossings.csv',index=False)
    ff=pd.DataFrame(forecasts);ff.to_csv(O/'forecasts.csv',index=False)
    ff['squared_error']=ff.error**2;ff['abs_error']=ff.error.abs()
    ff.groupby(['series','horizon_years','method']).agg(n=('error','size'),rmse=('squared_error',lambda v:np.sqrt(v.mean())),mae=('abs_error','mean')).reset_index().to_csv(O/'forecast_scores.csv',index=False)
    synthetic_results=[]
    for kind,cfg in CONFIG.items():synthetic_results+=synthetic(cfg['n'],cfg['min_size'],thresholds[kind])
    pd.DataFrame(synthetic_results).to_csv(O/'synthetic.csv',index=False)
    # Exact paired log endpoint decomposition under original filing vintages.
    windows=[('1995-10-31','2000-10-31'),('2000-10-31','2009-10-31'),('2009-10-31','2021-10-31'),('2021-10-31',CUTOFF)]
    rows=[]
    for start,end in windows:
        t0,t1=pd.Timestamp(start),pd.Timestamp(end); span=(t1-t0).days/365.2425
        z=m.loc[[t0,t1],['close','adj_close','eps','pe','revenue_ps','ocf_ps','fcf_ps']]
        dif=np.log(z.iloc[1]/z.iloc[0]); row={'start':start,'end':end,'years':span}
        for key,val in dif.items(): row[key+'_log_pa']=val/span
        row['dividend_adjustment_log_pa']=(dif.adj_close-dif.close)/span
        row['identity_error']=dif.close-dif.eps-dif.pe;rows.append(row)
    pd.DataFrame(rows).to_csv(O/'diagnostic_periods.csv',index=False)
    valid=m.pe.notna();err=np.max(np.abs(np.log(m.loc[valid,'close'])-np.log(m.loc[valid,'eps'])-np.log(m.loc[valid,'pe'])))
    assert err<1e-12
    m.to_csv(O/'monthly_panel.csv');a.to_csv(O/'annual_filing_panel.csv')
    jsonout('audit.json',dict(daily_rows=len(p),monthly_rows=len(m),annual_rows=len(a),first_month=str(m.index.min().date()),last_month=str(m.index.max().date()),first_filing=str(a.filing_date.min().date()),last_filing=str(a.filing_date.max().date()),max_log_identity_error=err,source_counts=p.source.value_counts().to_dict(),price_split_event_ratio={str(t.date()):float(v) for t,v in p.close.div(p.close.shift()).loc[p.stock_splits>1].items()},input_sha256={f.name:digest(f) for f in sorted(I.glob('*')) if f.suffix=='.csv'}))
    fig,axs=plt.subplots(3,1,figsize=(12,10),sharex=True,layout='constrained')
    for col,label in [('close','Split-adjusted close'),('adj_close','Dividend-adjusted close')]:
        axs[0].plot(m.index,m[col],label=label)
    axs[0].set_yscale('log');axs[0].legend();axs[0].set_ylabel('USD, log scale')
    for e in events:
        if e['series']=='adj_close':
            axs[0].axvline(pd.Timestamp(e['alarm'] if e['method']=='online' else e['boundary']),color='tab:red' if e['method']=='online' else 'tab:gray',linestyle='--',alpha=.8)
    for col in ['eps','revenue_ps','ocf_ps','fcf_ps']:
        axs[1].plot(a.index,a[col],label=col,marker='.',ms=3)
    axs[1].set_yscale('log');axs[1].legend();axs[1].set_ylabel('USD/share, log scale')
    axs[2].plot(m.index,m.pe,label='P / most recent original FY EPS')
    axs[2].plot(m.index,m.price_to_revenue,label='Price/revenue per share')
    axs[2].set_yscale('log');axs[2].legend();axs[2].set_ylabel('Multiple, log scale')
    fig.suptitle('Microsoft: original filing vintages and adjusted share-price history\nRed = online alarm; gray = retrospective total-return boundary')
    fig.savefig(O/'regimes.png',dpi=150);plt.close(fig)
    print('Thresholds:',thresholds,'Events:',len(events),'Audit:',err)
if __name__=='__main__':main()

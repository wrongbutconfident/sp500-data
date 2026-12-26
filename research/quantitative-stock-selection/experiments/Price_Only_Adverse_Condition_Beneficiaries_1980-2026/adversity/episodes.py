import pandas as pd,numpy as np
B=pd.read_parquet('benchmark_returns.parquet')
M=pd.read_parquet('membership.parquet')
U={'SP500':pd.read_parquet('sp500_returns.parquet'),'World88':pd.read_parquet('world_returns.parquet')}
W=pd.read_csv('locked_methods.csv');DIAG={'CALM','RGLD','FNV','WPM','OR'}
def agg(x,f):
 if f=='D':return x
 g=pd.MultiIndex.from_arrays([x.index.year,x.index.to_period('W-FRI')]) if f=='W' else x.index.to_period(f)
 n=x.groupby(g).size();a=((1+x).groupby(g).prod(min_count=1)-1).where(x.groupby(g).count().eq(n,axis=0))
 a.index=pd.DatetimeIndex(pd.Series(x.index,index=x.index).groupby(g).max().values)
 return a
def signal(x,m,q,metric):
 i=np.flatnonzero(np.isfinite(m)); k=max(1,int(len(i)*q));j=i[np.argsort(m[i],kind='stable')[:k]] if q<1 else i
 if q<1:j=j[m[j]<0]
 if len(j)<5:return np.full(x.shape[1],np.nan)
 z=m[j];v=x[j];mean=v.mean(axis=0);cov=((z-z.mean())[:,None]*(v-mean)).sum(axis=0)/(len(j)-1);sd=v.std(axis=0,ddof=1);sm=z.std(ddof=1)
 return {'abs':mean,'excess':mean-z.mean(),'neg_beta':-cov/sm**2,'neg_corr':-cov/(sd*sm),'neg_cov':-cov,'ordinary_mean':mean,'ordinary_neg_beta':-cov/sm**2,'ordinary_neg_corr':-cov/(sd*sm),'ordinary_neg_vol':-sd}[metric]
events=[];result=[];diags=[]
for ref in ['cap','equal']:
 m=B[ref].dropna();wealth=(1+m).cumprod();peak=wealth.index[0];pv=wealth.iloc[0];trough=peak;tv=pv;eid=0
 for d,v in wealth.items():
  if v>=pv:
   if tv/pv-1<=-.10:
    events.append((ref,eid,peak,trough,d,tv/pv-1,False));eid+=1
   peak=trough=d;pv=tv=v
  elif v<tv:trough=d;tv=v
 if tv/pv-1<=-.1:events.append((ref,eid,peak,trough,pd.NaT,tv/pv-1,True))
 for event in [e for e in events if e[0]==ref]:
  _,eid,peak,trough,recovery,drawdown,opened=event
  # Isolate peak-to-trough phase; disjoint full recovery cycles. Peak return excluded.
  for uname,R in U.items():
   R=R.sort_index(axis=1);future=R.loc[(R.index>peak)&(R.index<=trough)]
   total=(1+future).prod()-1;total[~future.notna().all()]=np.nan
   for ticker in sorted(DIAG&set(R.columns)):
    if uname=='World88':diags.append((ref,eid,peak,trough,ticker,total[ticker],drawdown,2011<=peak.year<=2025 and trough.year<=2025))
   origin=pd.Timestamp(peak.year,1,1);first=R.index[R.index>=origin][0]
   h=R.loc[(R.index>=origin-pd.DateOffset(years=10))&(R.index<origin)]
   if len(h)<2400 or not B[ref].reindex(h.index).notna().all():continue
   eligible=h.notna().all()&h.std().gt(0)
   if uname=='SP500':
    roster=set(M.loc[(M.start<=first)&(M.end.isna()|(M.end>first)),'ticker']);eligible&=R.columns.isin(roster)
   else:eligible&=~R.columns.isin(DIAG)
   names=R.columns[eligible].tolist()
   if len(names)<10:continue
   for a in W[W.reference==ref].itertuples():
    lo=origin-pd.DateOffset(years=a.lookback)
    x=pd.concat([B[ref].rename('__market__'),R[names]],axis=1).loc[lo:origin-pd.Timedelta(days=1)]
    z=agg(x,a.frequency);score=signal(z.iloc[:,1:].to_numpy(),z.iloc[:,0].to_numpy(),a.q,a.metric)
    if not np.isfinite(score).all():continue
    # Select before any episode return. No replacement using future completeness.
    top=np.argsort(-score,kind='stable')[:max(1,int(np.ceil(len(names)*.1)))]
    f=total.reindex(names);sel=f.iloc[top]
    result.append((uname,ref,eid,peak,trough,drawdown,2011<=peak.year<=2025 and trough.year<=2025,origin,a.type,len(names),int(f.notna().sum()),len(top),int(sel.notna().sum()),sel.mean(),f.mean(),(sel.dropna()>0).mean(),' '.join(sel.index)))
pd.DataFrame(events,columns=['reference','episode','peak','trough','recovery','market_return','open']).to_csv('episodes.csv',index=False)
d=pd.DataFrame(diags,columns=['reference','episode','peak','trough','ticker','return','market_return','test']);d.to_csv('diagnostic_episodes.csv',index=False)
q=pd.DataFrame(result,columns=['universe','reference','episode','peak','trough','market_return','test','signal_origin','method_type','eligible','future_complete','top_n','top_complete','top_mean','all_mean','top_positive','top_tickers']);q.to_csv('episode_method_results.csv',index=False)
print('episodes',pd.DataFrame(events).groupby(0).size())
print('TEST EPISODES\n',q[q.test].groupby(['universe','reference','method_type'])[['top_mean','all_mean','top_positive']].mean().to_string())
print('DIAGNOSTICS all available episodes\n',d.groupby(['reference','ticker'])['return'].agg(['count','mean','median',lambda s:(s.dropna()>0).mean()]).to_string())

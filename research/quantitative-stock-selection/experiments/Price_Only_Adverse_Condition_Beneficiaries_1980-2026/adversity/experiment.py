import pandas as pd,numpy as np
from scipy.stats import rankdata,t
from pathlib import Path
import hashlib,json,warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
for f,h in json.loads(Path('manifest.json').read_text())['frozen_inputs'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
B=pd.read_parquet('benchmark_returns.parquet')
M=pd.read_parquet('membership.parquet')
U={'SP500':pd.read_parquet('sp500_returns.parquet'),'World88':pd.read_parquet('world_returns.parquet')}
DIAG={'CALM','RGLD','FNV','WPM','OR'}
freqs=['D','W','M','Q','Y'];qs=[.05,.10,.20,.50];Ls=[2,3,5,10];Hs=[1,3,5]
metrics=['abs','excess','neg_beta','neg_corr','neg_cov']
controls=['ordinary_mean','ordinary_neg_beta','ordinary_neg_corr','ordinary_neg_vol']
# Aggregate nonoverlapping calendar bins. Split weeks at New Year so no bar crosses signal dates.
def aggregate(x,f):
 if f=='D':return x
 if f=='W':g=pd.MultiIndex.from_arrays([x.index.year,x.index.to_period('W-FRI')])
 else:g=x.index.to_period(f)
 n=x.groupby(g).size(); count=x.groupby(g).count()
 a=(1+x).groupby(g).prod(min_count=1)-1
 a=a.where(count.eq(n,axis=0))
 a.index=pd.DatetimeIndex(pd.Series(x.index,index=x.index).groupby(g).max().values)
 return a
def tail_indices(m,q):
 good=np.flatnonzero(np.isfinite(m))
 k=max(1,int(np.floor(len(good)*q)))
 j=good[np.argsort(m[good],kind='stable')[:k]]
 return j[m[j]<0]
def stats(x,m,q):
 ix=tail_indices(m,q) if q<1 else np.flatnonzero(np.isfinite(m))
 y=x[ix];z=m[ix];n=len(ix);out=np.full((5,x.shape[1]),np.nan)
 if n==0:return out,n,np.full(x.shape[1],np.nan)
 good=np.isfinite(y).all(axis=0);v=y[:,good]
 a=v.mean(axis=0);out[0,good]=a;out[1,good]=a-z.mean()
 if n>=2:
  cov=((z-z.mean())[:,None]*(v-a)).sum(axis=0)/(n-1);sd=v.std(axis=0,ddof=1);sm=z.std(ddof=1)
  if sm>0:
   out[2,good]=-cov/sm**2;out[3,good]=-cov/(sm*sd);out[4,good]=-cov
  se=np.full(x.shape[1],np.nan);se[good]=sd/np.sqrt(n)
 else:se=np.full(x.shape[1],np.nan)
 return out,n,se
def evaluate(pred,target,persist):
 mask=np.isfinite(pred)&np.isfinite(target);n=mask.sum()
 if n<10:return (n,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan)
 p=pred[mask];y=target[mask];rr=rankdata(p);rt=rankdata(y)
 ic=np.corrcoef(rr,rt)[0,1] if rr.std()>0 and rt.std()>0 else np.nan
 # rank ties by pre-sorted ticker, not future outcome.
 top=np.argsort(-p,kind='stable')[:max(1,int(np.ceil(n*.1)))]
 bot=np.argsort(p,kind='stable')[:len(top)]
 ok=np.isfinite(pred)&np.isfinite(persist)
 rho=np.corrcoef(rankdata(pred[ok]),rankdata(persist[ok]))[0,1] if ok.sum()>=10 and np.std(pred[ok])>0 and np.std(persist[ok])>0 else np.nan
 return n,ic,y[top].mean(),y[top].mean()-y.mean(),(y[top]>0).mean(),y[top].mean()-y[bot].mean(),rho
rows=[];samples=[];coverage=[];latest=[];diagnostic=[];year_episodes=[]
# all futures end <= 2025-12-31. Primary common 10-year complete pre-origin history.
for uname,R in U.items():
 R=R.sort_index(axis=1)
 for ref in ['cap','equal']:
  bars={f:aggregate(pd.concat([B[ref].rename('__market__'),R],axis=1),f) for f in freqs}
  for year in range(1980,2027):
   origin=pd.Timestamp(year,1,1);first=R.index[R.index>=origin][0]
   train10=R.loc[(R.index>=origin-pd.DateOffset(years=10))&(R.index<origin)]
   bm=B[ref].reindex(train10.index)
   if len(train10)<2400 or not bm.notna().all():continue
   eligible=train10.notna().all() & train10.std().gt(0)
   if uname=='SP500':
    roster=set(M.loc[(M.start<=first)&(M.end.isna()|(M.end>first)),'ticker'])
    eligible&=R.columns.isin(roster)
   else:eligible&=~R.columns.isin(DIAG)
   names=R.columns[eligible].tolist()
   diag=[] if uname=='SP500' else [x for x in DIAG if x in R and train10[x].notna().all() and train10[x].std()>0]
   allnames=names+sorted(diag)
   if len(names)<10:continue
   # same complete-10-year cohort for each lookback, no future filter in signals.
   futures={}
   for h in Hs:
    end=pd.Timestamp(year+h,1,1)
    if end>pd.Timestamp('2026-01-01'):continue
    FUT={}
    for f in freqs:
     z=bars[f].loc[(bars[f].index>=origin)&(bars[f].index<end),['__market__']+allnames]
     FUT[f]=(z.iloc[:,1:].to_numpy(),z.iloc[:,0].to_numpy())
    xx,mm=FUT['M'];target,nf,_=stats(xx,mm,.2)
    # Require full forward monthly history, not merely presence during worst months.
    complete=np.isfinite(xx).all(axis=0)&np.isfinite(mm).all()
    y=target[0];y[~complete]=np.nan
    if nf<2:y[:]=np.nan
    futures[h]=(FUT,y,nf,complete)
    coverage.append((uname,ref,year,h,len(names),int(complete[:len(names)].sum()),nf))
   for L in Ls:
    lo=pd.Timestamp(year-L,1,1)
    for f in freqs:
     z=bars[f].loc[(bars[f].index>=lo)&(bars[f].index<origin),['__market__']+allnames]
     x=z.iloc[:,1:].to_numpy();m=z.iloc[:,0].to_numpy()
     if not np.isfinite(m).all():continue
     for q in [*qs,1.]:
      s,n,se=stats(x,m,q)
      if q==1:
       s=np.vstack([s[0],s[2],s[3],-x.std(axis=0,ddof=1)]);me=controls
      else:me=metrics
      samples.append((uname,ref,year,L,f,q,len(m),n,len(names),n>=5))
      if year==2026:
       for j,metric in enumerate(me):
        if n>=1:
         for i,ticker in enumerate(allnames):
          latest.append((uname,ref,year,L,f,q,metric,ticker,s[j,i],n,se[i] if metric=='abs' else np.nan,ticker in DIAG))
      if n<5:continue
      for h,(FUT,y,nf,complete) in futures.items():
       xx,mm=FUT[f];fs,fn,fse=stats(xx,mm,q)
       if q==1:fs=np.vstack([fs[0],fs[2],fs[3],-xx.std(axis=0,ddof=1)])
       if fn<5:fs[:]=np.nan
       fs[:,~complete]=np.nan
       nn=len(names)
       for j,metric in enumerate(me):
        ev=evaluate(s[j,:nn],y[:nn],fs[j,:nn])
        rows.append((uname,ref,year,h,L,f,q,metric,n,fn,nf,*ev))
        if diag and q<1:
         for i in range(nn,len(allnames)):
          diagnostic.append((ref,year,h,L,f,q,metric,allnames[i],s[j,i],fs[j,i],y[i],n,fn))
  print('completed',uname,ref,flush=True)
cols=['universe','reference','origin','horizon','lookback','frequency','q','metric','train_tail','future_tail_same','future_tail_common','n','ic','top_future_mean','lift','positive_hit','top_bottom_spread','persistence']
pd.DataFrame(rows,columns=cols).to_parquet('origin_results.parquet',compression='zstd',index=False)
pd.DataFrame(samples,columns=['universe','reference','origin','lookback','frequency','q','n_bars','tail_n','eligible','supported']).to_csv('sample_sizes.csv.gz',index=False,compression='gzip')
pd.DataFrame(coverage,columns=['universe','reference','origin','horizon','eligible','forward_complete','forward_tail_months']).to_csv('forward_coverage.csv',index=False)
pd.DataFrame(latest,columns=['universe','reference','origin','lookback','frequency','q','metric','ticker','score','tail_n','mean_se','held_out']).to_parquet('latest_signals.parquet',compression='zstd',index=False)
pd.DataFrame(diagnostic,columns=['reference','origin','horizon','lookback','frequency','q','metric','ticker','score','forward_same','forward_common','train_tail','future_tail_same']).to_parquet('diagnostic_history.parquet',compression='zstd',index=False)

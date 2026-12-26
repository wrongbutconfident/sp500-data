import argparse,pathlib
import numpy as np,pandas as pd
P=pathlib.Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--out',required=True);a=p.parse_args();c=P(a.cache);o=P(a.out)
 dates=pd.DatetimeIndex(np.load(c/'dates.npy'));names=np.load(c/'tickers.npy');roster=pd.read_csv(o/'input_tickers.csv');ids=np.flatnonzero(np.isin(names,roster.ticker));idx={k:i for i,k in enumerate(names[ids])}
 r=np.load(c/'returns.npy',mmap_mode='r')[:,ids];A=np.load(c/'active.npy',mmap_mode='r')[:,ids];missing=np.vstack([np.zeros((1,len(ids)),np.int32),np.cumsum(~np.isfinite(r),axis=0,dtype=np.int32)])
 m=dates.to_period('M');month=np.r_[True,m[1:]!=m[:-1]];base=pd.DatetimeIndex(np.where(month,m.start_time.to_numpy(),dates.to_numpy()));lo=dates.searchsorted(base-pd.DateOffset(years=3))
 e=pd.read_csv(o/'target_events.csv.gz',parse_dates=['date']);s=pd.read_csv(o/'summary.csv');assert s.strategy.nunique()==160;rows=[]
 for (u,y,rule),g in e.groupby(['universe','start','rule']):
  prev=set();adds=bad=dup=nonmember=0
  for row in g.itertuples():
   syms=row.tickers.split();dup+=len(syms)-len(set(syms));d=dates.get_loc(row.date);new=set(syms)-prev;adds+=len(new)
   if u=='member':nonmember+=sum(not bool(A[d,idx[k]]) for k in syms)
   if new:
    ix=[idx[k] for k in new];bad+=int((missing[d,ix]-missing[lo[d],ix]>0).sum())
   prev=set(syms)
  assert dup==nonmember==bad==0,(u,y,rule,dup,nonmember,bad)
  rows.append((u,y,rule,len(g),adds,dup,nonmember,bad))
 pd.DataFrame(rows,columns=['universe','start','rule','events','new_additions','duplicates','nonmember','incomplete_history']).to_csv(o/'audit.csv',index=False)
 print(pd.DataFrame(rows).iloc[:,3:].sum().to_list())
if __name__=='__main__':main()

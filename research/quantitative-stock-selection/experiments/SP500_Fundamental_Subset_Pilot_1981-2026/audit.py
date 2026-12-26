import argparse,pathlib
import numpy as np,pandas as pd
P=pathlib.Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--out',required=True);a=p.parse_args();c=P(a.cache);o=P(a.out)
 dates=pd.DatetimeIndex(np.load(c/'dates.npy'));names=np.load(c/'tickers.npy');idx={k:i for i,k in enumerate(names)};r=np.load(c/'returns.npy',mmap_mode='r');A=np.load(c/'active.npy',mmap_mode='r')
 events=pd.read_csv(o/'target_events.csv.gz',parse_dates=['date']);s=pd.read_csv(o/'summary.csv');assert s.strategy.nunique()==80
 rows=[]
 for (u,y,rule),g in events.groupby(['universe','start','rule']):
  prev=set();adds=0;bad=0;dup=0;nonmember=0;limit=58 if 'equal_all' in rule else 25 if '25' in rule else 50
  for row in g.itertuples():
   syms=row.tickers.split();dup+=len(syms)-len(set(syms));assert len(syms)<=limit;d=dates.get_loc(row.date)
   if u=='member':nonmember+=sum(not bool(A[d,idx[k]]) for k in syms)
   new=set(syms)-prev;adds+=len(new);lo=dates.searchsorted(row.date.replace(day=1)-pd.DateOffset(years=2 if 'minvar2y' in rule else 3))
   for k in new:bad+=int(not np.isfinite(r[lo:d,idx[k]]).all())
   prev=set(syms)
  assert dup==nonmember==bad==0,(u,y,rule,dup,nonmember,bad)
  rows.append((u,y,rule,len(g),adds,dup,nonmember,bad))
 pd.DataFrame(rows,columns=['universe','start','rule','target_events','new_additions','duplicate_targets','nonmember_targets','incomplete_history_additions']).to_csv(o/'support_audit.csv',index=False)
 print(pd.DataFrame(rows).iloc[:,3:].sum().to_list())
if __name__=='__main__':main()

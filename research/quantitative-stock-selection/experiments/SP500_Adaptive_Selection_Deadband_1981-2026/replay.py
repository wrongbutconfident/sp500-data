import argparse,ctypes as ct,pathlib
import pandas as pd,numpy as np
from run import COST,PERIODS
P=pathlib.Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--cache',required=True);p.add_argument('--tag',required=True);a=p.parse_args();o=P(a.out);c=P(a.cache);tag=a.tag
 dates=pd.DatetimeIndex(np.load(c/'dates.npy'));first=dates.searchsorted('1981-01-01');dd=dates[first:];yy=dd.year.to_numpy();D=len(dd)
 F=np.load(c/'factor.npy',mmap_mode='r')[first:];G=np.load(c/'good.npy',mmap_mode='r')[first:];A=np.load(c/'active.npy',mmap_mode='r')[first:];rf=np.load(c/'rf.npy')[first:];N=F.shape[1]
 z=np.load(o/(tag+'_support.npz'));strategies=z['strategies'];events=z['event_day'];event_s=z['event_strategy'];targets=z['target_ids'];support=np.full((D,50),-1,np.int32)
 lib=ct.CDLL(str(P(__file__).resolve().parent/'replay.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.replay.argtypes=[ct.c_int,ct.c_int,dp,bp,bp,ip,dp]
 paths=[];summary=[];masks={(lo,hi):(yy>=lo)&(yy<=hi) for lo,hi in PERIODS}
 for j,label in enumerate(strategies):
  ed=events[event_s==j];ts=targets[event_s==j];assert ed[0]==0
  for k,d in enumerate(ed):support[d:ed[k+1] if k+1<len(ed) else D]=ts[k]
  out=np.empty((D,8));lib.replay(D,N,F,G,A,support,out);assert np.isfinite(out).all() and (out[:,0]>0).all();paths.append(out.copy());turn=out[:,1]+out[:,2]
  for bps in COST:
   net=out[:,0]*(1-bps/10000*out[:,1])*(1-bps/10000*out[:,2])-1
   for (lo,hi),mask in masks.items():
    x=net[mask];ex=x-rf[mask];wealth=np.cumprod(np.r_[1,1+x]);n=hi-lo+1;z=out[mask]
    summary.append(dict(strategy=label,model=label.split('|')[0],rule=label.split('|')[1],cost_bps=bps,period=f'{lo}-{hi}',cagr=wealth[-1]**(1/n)-1 if hi!=2026 else np.nan,total_return=wealth[-1]-1,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),mean_annual_oneway_turnover=turn[mask].sum()/(2*n),mean_holdings=z[:,3].mean(),mean_cash_weight=z[:,4].mean(),weight_resets=int(z[:,6].sum()),support_changes=int(z[:,7].sum())))
 np.savez_compressed(o/(tag+'_replay_paths.npz'),paths=np.array(paths),strategies=strategies,dates=dd.strftime('%Y-%m-%d').to_numpy(dtype='U10'),fields=np.array(['gross_factor','exit_turn','trade_turn','holdings','cash','stale','weight_reset','support_change']))
 pd.DataFrame(summary).to_csv(o/(tag+'_replay.csv'),index=False);print(tag,'replay done',flush=True)
if __name__=='__main__':main()

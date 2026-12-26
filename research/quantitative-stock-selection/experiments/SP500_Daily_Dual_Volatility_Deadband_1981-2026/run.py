import argparse,pathlib,ctypes as ct,json,hashlib,zipfile,xml.etree.ElementTree as E
import numpy as np,pandas as pd
P=pathlib.Path
COST=[0,1,5,10,25,50]
def h(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read_ods(path):
 ns={'t':'urn:oasis:names:tc:opendocument:xmlns:table:1.0','p':'urn:oasis:names:tc:opendocument:xmlns:text:1.0'}
 with zipfile.ZipFile(path) as z:root=E.fromstring(z.read('content.xml'))
 rows=[]
 for row in root.findall('.//t:table/t:table-row',ns):
  x=[' '.join(p.itertext()) for c in row.findall('t:table-cell',ns) for p in c.findall('p:p',ns)]
  if x and x[0]!='Symbol':rows.append(x[:2])
 out=pd.DataFrame(rows,columns=['ticker','company']);assert len(out)==58 and out.ticker.nunique()==58
 return out
class Window:
 def __init__(self,x,valid,lo,hi):
  self.x=x;self.valid=valid;self.lo=lo;self.hi=hi;z=x[lo:hi];self.s=z.sum(0);self.ss=z.T@z;self.count=valid[lo:hi].sum(0)
 def advance(self,lo,hi):
  assert lo>=self.lo and hi>=self.hi
  for k in range(self.lo,lo):
   z=self.x[k];self.s-=z;self.ss-=np.outer(z,z);self.count-=self.valid[k]
  for k in range(self.hi,hi):
   z=self.x[k];self.s+=z;self.ss+=np.outer(z,z);self.count+=self.valid[k]
  self.lo=lo;self.hi=hi
 def cov(self):
  n=self.hi-self.lo;return (self.ss-np.outer(self.s,self.s)/n)*252/(n-1),self.count==n
def rules():
 # Nine simple deadband pairs + no-deadband control per weighting scheme.
 return [(f'{"weighted" if w else "equal"}|s{100*s:g}%|w{100*t:g}%',s,t,w) for w in [0,1] for s,t in [(0,0)]+[(s,t) for s in [.0025,.005,.01] for t in [.0025,.005,.01]]]
def main():
 p=argparse.ArgumentParser()
 for n in ['cache','prices','inputs','ods','out']:p.add_argument('--'+n,required=True)
 a=p.parse_args();c=P(a.cache);o=P(a.out);o.mkdir(exist_ok=True,parents=True)
 manifest=json.loads((c/'manifest.json').read_text());assert h(a.prices)==manifest['price_sha256']=='188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68'
 for f,d in manifest['prior_inputs'].items():assert h(P(a.inputs)/f)==d
 names=np.load(c/'tickers.npy');roster=read_ods(a.ods);ids=np.flatnonzero(np.isin(names,roster.ticker));assert len(ids)==58;syms=names[ids];N=len(ids)
 dates=pd.DatetimeIndex(np.load(c/'dates.npy'));r=np.ascontiguousarray(np.load(c/'returns.npy',mmap_mode='r')[:,ids]);F=np.ascontiguousarray(np.load(c/'factor.npy',mmap_mode='r')[:,ids]);G=np.ascontiguousarray(np.load(c/'good.npy',mmap_mode='r')[:,ids]);A=np.ascontiguousarray(np.load(c/'active.npy',mmap_mode='r')[:,ids]);rf=np.load(c/'rf.npy')
 valid=np.isfinite(r);x=np.where(valid,r,0.);m=dates.to_period('M');month=np.r_[True,m[1:]!=m[:-1]];base=pd.DatetimeIndex(np.where(month,m.start_time.to_numpy(),dates.to_numpy()));starts={y:dates.searchsorted(base-pd.DateOffset(years=y)) for y in [1,3]}
 lib=ct.CDLL(str(P(__file__).resolve().parent/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.dual_step.argtypes=[ct.c_void_p,ct.c_int,dp,bp,dp,bp,bp,bp,dp,dp,ip,dp,ip,dp];lib.dual_step.restype=None
 rs=rules();K=len(rs);sthr=np.array([v[1] for v in rs]);wthr=np.array([v[2] for v in rs]);weighted=np.array([v[3] for v in rs],np.int32)
 years=[1981,1999,2011,2019];firsts={y:dates.searchsorted(f'{y}-01-01') for y in years};first=firsts[1981];win={y:Window(x,valid,starts[y][first],first) for y in [1,3]}
 contexts={};outputs={};pre={};events=[];last=[];ones=np.ones(N,np.uint8)
 for d in range(first,len(dates)):
  for y in win:win[y].advance(starts[y][d],d)
  V,ov=win[1].cov();C,oc=win[3].cov();vv=V.diagonal();cc=C.diagonal();scale=np.sqrt(np.maximum(vv,0)/np.maximum(cc,1e-14));Q=np.ascontiguousarray(C*scale[:,None]*scale[None,:]);ok0=ov&oc&(vv>1e-14)&(cc>1e-14)
  for gate in ['member','traded']:
   act=A[d] if gate=='member' else ones;ok=np.ascontiguousarray(ok0&(act>0),np.uint8)
   for y in years:
    if d<firsts[y]:continue
    key=(gate,y)
    if key not in contexts:
     contexts[key]=lib.create(N,K);outputs[key]=np.empty((K,len(dates)-d,22));pre[key]=np.full((K,58),-1,np.int32)
    buf=np.empty((K,22));sup=np.empty((K,58),np.int32);actual=np.empty((K,N));lib.dual_step(contexts[key],N,Q,ok,F[d],G[d],G[d-1],act,sthr,wthr,weighted,buf,sup,actual);outputs[key][:,d-firsts[y]]=buf
    ss=np.sort(sup,axis=1);ch=np.flatnonzero(np.any(ss!=pre[key],axis=1))
    for j in ch:events.append((gate,y,rs[j][0],str(dates[d].date()),' '.join(syms[k] for k in ss[j] if k>=0)))
    pre[key]=ss
    if d==len(dates)-1:
     for j in range(K):
      for k in range(N):
       if actual[j,k]>0 or k in sup[j]:last.append((gate,y,rs[j][0],syms[k],actual[j,k],k in sup[j]))
  if month[d] and dates[d].month==1 and dates[d].year%5==0:print(dates[d].date(),'done',flush=True)
 for ctx in contexts.values():lib.destroy(ctx)
 fields=['gross_factor','forced_turn','voluntary_turn','holdings','cash','stale','selection_event','reset','missing','frozen','forced_exit','exit_no_quote','swaps','mandatory','eligibility_kicks','weight_event','selection_vol_gain','weight_vol_gain','optimizer_cap_hits','selected_count','effective_holdings','max_weight'];summary=[]
 for (gate,y),out in outputs.items():
  assert np.isfinite(out).all() and (out[:,:,0]>0).all()
  dd=dates[firsts[y]:];yy=dd.year.to_numpy();rr=rf[firsts[y]:];labels=[f'{gate}|{y}|{r[0]}' for r in rs]
  np.savez_compressed(o/f'paths_{gate}_{y}.npz',strategies=np.array(labels),dates=dd.strftime('%Y-%m-%d').to_numpy(dtype='U10'),paths=out,fields=np.array(fields))
  for j,rule in enumerate(rs):
   q=out[j];turn=q[:,1]+q[:,2]
   for b in COST:
    ret=q[:,0]*(1-b/10000*q[:,1])*(1-b/10000*q[:,2])-1
    for lo,hi in [(y,2025),(2026,2026)]+[(k,k) for k in range(y,2026)]:
     mask=(yy>=lo)&(yy<=hi);z=q[mask];x=ret[mask];ex=x-rr[mask]; wealth=np.cumprod(np.r_[1,1+x]);ny=hi-lo+1
     summary.append(dict(strategy=labels[j],universe=gate,start=y,rule=rule[0],weighting='weighted' if rule[3] else 'equal',selection_threshold=rule[1],weight_threshold=rule[2],cost_bps=b,period=f'{lo}-{hi}',years=ny,total_return=wealth[-1]-1,cagr=wealth[-1]**(1/ny)-1 if hi<2026 else np.nan,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),annual_oneway_turnover=turn[mask].sum()/(2*ny),mean_target=z[:,19].mean(),min_target=z[:,19].min(),max_target=z[:,19].max(),mean_effective_holdings=z[:,20].mean(),mean_max_weight=z[:,21].mean(),max_weight=z[:,21].max(),selection_events=int(z[:,6].sum()),weight_events=int(z[:,15].sum()),mandatory_events=int(z[:,13].sum()),reset_events=int(z[:,7].sum()),optimizer_cap_hits=int(z[:,18].sum()),mean_cash=z[:,4].mean(),forced_exits=int(z[:,10].sum()),forced_exit_no_quote=int(z[:,11].sum())))
 pd.DataFrame(summary).to_csv(o/'summary.csv',index=False);pd.DataFrame(events,columns=['universe','start','rule','date','tickers']).to_csv(o/'target_events.csv.gz',index=False,compression='gzip');pd.DataFrame(last,columns=['universe','start','rule','ticker','actual_weight','selected']).to_csv(o/'latest_holdings.csv',index=False);roster.to_csv(o/'input_tickers.csv',index=False)
 (o/'manifest.json').write_text(json.dumps(dict(dataset=manifest,ods_sha256=h(a.ods),tickers=syms.tolist(),costs=COST,strategies=len(outputs)*K,latest=str(dates[-1].date())),indent=2))
 print('DONE',flush=True)
if __name__=='__main__':main()

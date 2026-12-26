from pathlib import Path
import numpy as np,pandas as pd,hashlib,json
P=Path(__file__).resolve().parent;I=P/'inputs';O=P/'results';O.mkdir(exist_ok=True)
T=[0,.1,.2,.3,.4,.5,.6,.75,1];L=[5,7,10];H=[1,3,5,10];M=['sharpe','cagr','sortino','positive','trend']
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def load(u):
 for f,d in json.loads((I/'derived_hashes.json').read_text()).items():assert sha(I/f)==d
 cal=pd.read_csv(I/'calendar_rf.csv',parse_dates=['dt']);D=pd.DatetimeIndex(cal.dt);rf=cal.rf.to_numpy()
 p=pd.read_parquet(I/('sp_prices.parquet' if u=='SP' else 'world_prices.parquet'));assert p.index.equals(D);names=p.columns.to_numpy();px=np.ascontiguousarray(p.to_numpy());A=np.ones(px.shape,bool)
 if u=='SP':
  A[:]=False;ix={t:i for i,t in enumerate(names)}
  for z in pd.read_parquet(I/'membership.parquet').itertuples():
   lo=D.searchsorted(z.start);hi=len(D) if pd.isna(z.end) else D.searchsorted(z.end);A[lo:hi,ix[z.ticker]]=True
 r=np.full_like(px,np.nan);r[1:]=px[1:]/px[:-1]-1
 return D,rf,names,px,A,r
def scores(x,rf,months,years):
 ex=x-rf[:,None];mu=ex.mean(0);sd=ex.std(0,ddof=1);lg=np.log1p(x);cum=np.cumsum(lg,axis=0);t=np.arange(len(x),dtype=float);t-=t.mean();z=cum-cum.mean(0);slope=t@z/(t@t);res=z-t[:,None]*slope
 cex=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(lg-np.log1p(rf)[:,None],axis=0)])
 ends=np.flatnonzero(np.r_[months[1:]!=months[:-1],True])+1;ends=ends[ends>=252]
 with np.errstate(divide='ignore',invalid='ignore'):
  return np.stack([mu/sd*np.sqrt(252),np.expm1(lg.sum(0)/years),mu/np.sqrt(np.mean(np.minimum(ex,0)**2,axis=0))*np.sqrt(252),((cex[ends]-cex[ends-252])>0).mean(0),slope*252/np.sqrt(np.mean(res**2,axis=0))],axis=1)
def run(u):
 D,rf,names,p,A,r=load(u);rows=[];starts={y:D.searchsorted(f'{y}-01-01') for y in range(1970,2028)};N=len(names)
 for y in range(1981,2027):
  d=starts[y];ids=np.flatnonzero(A[d]);z=pd.DataFrame({'universe':u,'year':y,'ticker':names[ids]})
  for l in L:
   lo=starts[y-l];x=r[lo:d][:,ids];ok=np.isfinite(x).all(0)&(np.nan_to_num(x).std(0)>1e-12)&np.isfinite(rf[lo:d]).all()
   a=np.full((len(ids),len(M)),np.nan)
   if ok.any():a[ok]=scores(x[:,ok],rf[lo:d],D[lo:d].to_period('M'),l)
   for j,m in enumerate(M):z[f'{m}{l}']=a[:,j]
  z['start_quote']=np.isfinite(p[d,ids]);z['eligible2']=np.isfinite(r[starts[y-2]:d][:,ids]).all(0)&(np.nan_to_num(r[starts[y-2]:d][:,ids]).std(0)>1e-7)
  for h in H:
   if y+h>2026:continue
   end=starts[y+h]-1;v=p[d:end+1][:,ids];valid=np.isfinite(v);last=np.where(valid,np.arange(len(v))[:,None],-1).max(0);terminal=v[np.maximum(last,0),np.arange(len(ids))];good=(last>=0)&valid[0];proxy=np.where(good,(terminal/v[0])**(1/h)-1,np.nan);z[f'f{h}']=proxy;z[f'endpoint{h}']=valid[-1]&good;z[f'exit{h}']=(~A[d:end+1,ids]).any(0);z[f'stale_days{h}']=len(v)-1-last;z[f'uncertain{h}']=good&~valid[-1]
  rows.append(z)
 a=pd.concat(rows,ignore_index=True);a.to_parquet(O/f'{u}_stock_year.parquet',index=False);print(u,'rows',len(a),flush=True)
if __name__=='__main__':
 for u in ['SP','World']:run(u)

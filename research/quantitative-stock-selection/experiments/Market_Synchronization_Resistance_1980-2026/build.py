import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import eigh
P=Path('inputs');DIAG={'CALM','RGLD','FNV','WPM','OR'}
for f,h in json.loads((P/'manifest.json').read_text())['frozen_inputs'].items():
 assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h,f
def load(u):
 R=pd.read_parquet(P/('sp500_returns.parquet' if u=='SP500' else 'world_returns.parquet')).sort_index(axis=1)
 M=pd.read_parquet(P/'membership.parquet');X=R.to_numpy(dtype=np.float64);idx=R.index;names=R.columns
 # weekly bins split at year end for annual signal integrity
 key=idx.year*100000+idx.to_period('W-FRI').asi8
 starts=np.r_[0,np.flatnonzero(key[1:]!=key[:-1])+1];ends=np.r_[starts[1:]-1,len(idx)-1]
 roster=np.zeros(X.shape,dtype=bool)
 if u=='SP500':
  lookup={name:j for j,name in enumerate(names)}
  for v in M.itertuples():
   if v.ticker not in lookup:continue
   a=idx.searchsorted(v.start);b=len(idx) if pd.isna(v.end) else idx.searchsorted(v.end);roster[a:b,lookup[v.ticker]]=True
 else:
  # Retrospective candidate list, but availability is causal: five prior daily valid observations.
  good=np.isfinite(X);roster[:]=False
  roster[5:]=np.logical_and.reduce([good[5-i:len(X)-i] for i in range(1,6)])&~names.isin(DIAG)
 W=np.array([np.prod(1+X[a:b+1],axis=0)-1 for a,b in zip(starts,ends)])
 return R,M,X,idx,names,starts,ends,roster,W
def ew_ref(w,member):
 obs=member&np.isfinite(w);z=np.where(obs,w,0);n=obs.sum();d=member.sum()
 den=n-obs;cnt=d-member
 return np.where((den>=.95*cnt)&(den>=10),(z.sum()-z)/den,np.nan)
def pca_loo(z,sd):
 # z: daily centered standardized unit-norm columns. Gram eigenvalues of correlation.
 # Rank-one secular equation for leading eigenvalue of G-z_j z_j^T.
 G=z@z.T;lam,Q=eigh(G,check_finite=False);a=Q.T@z;a2=a*a
 top=lam[-1];second=lam[-2];n=z.shape[1]
 lower=np.full(n,second);upper=np.full(n,top)
 # top eig after deletion lies in [lambda2,lambda1]; vectorized bisection
 for _ in range(30):
  m=(lower+upper)*.5;d=lam[:,None]-m
  d=np.where(abs(d)<1e-14,np.where(d>=0,1e-14,-1e-14),d)
  val=1-(a2/d).sum(axis=0)
  # secular function decreases with mu
  lower=np.where(val>0,m,lower);upper=np.where(val>0,upper,m)
 eig=(lower+upper)*.5
 den=lam[:,None]-eig;den=np.where(abs(den)<1e-14,np.where(den>=0,1e-14,-1e-14),den)
 vec=Q@(a/den);norm=np.linalg.norm(vec,axis=0);vec/=np.maximum(norm,1e-30)
 # fallback for near-degenerate or inaccurate eigenvectors; verify residual
 res=np.linalg.norm(G@vec-z*np.sum(z*vec,axis=0)-vec*eig,axis=0)
 bad=(res>1e-5*max(1,top))|~np.isfinite(res)
 for j in np.flatnonzero(bad):
  ll,uu=eigh(G-np.outer(z[:,j],z[:,j]),subset_by_index=[G.shape[0]-1,G.shape[0]-1],check_finite=False);eig[j]=ll[0];vec[:,j]=uu[:,0]
 weights=z.T@vec/sd[:,None];np.fill_diagonal(weights,0)
 weights*=np.where(weights.sum(axis=0)>=0,1,-1)
 weights/=np.maximum(abs(weights).sum(axis=0),1e-30)
 full=z.T@Q[:,-1]/sd;full*=1 if full.sum()>=0 else -1;full/=abs(full).sum()
 return top/n,eig/(n-1),full,weights,int(bad.sum()),float(np.max(res))
def factor(w,full,weights):
 ok=np.isfinite(w);z=np.nan_to_num(w,nan=0)
 den=np.abs(full[ok]).sum();f=z@full/den if den>=.8 else np.nan
 d=ok.astype(float)@np.abs(weights);v=np.where(d>=.8,z@weights/d,np.nan)
 return f,v
def compute_window(raw,sd):
 z=(raw-raw.mean(axis=0))/sd;z/=np.sqrt(raw.shape[0]-1)
 n=z.shape[1];zs=z.sum(axis=1);ss=np.dot(zs,zs)
 basecorr=(ss-n)/(n*(n-1));corr=((ss-2*zs@z+1)-(n-1))/((n-1)*(n-2))
 signs=np.sign(raw);s=signs.sum(axis=1);baseagree=np.mean(abs(s)/n);agree=np.mean(abs(s[:,None]-signs)/(n-1),axis=0)
 # cumulative peer return direction, equal weighted daily mean, sign determined by sum of daily log returns
 cum=np.log1p(raw).sum(axis=0);direction=np.sign(cum.mean());directions=np.sign((cum.sum()-cum)/(n-1))
 pc,pcs,full,weights,fall,res=pca_loo(z,sd)
 return [basecorr,pc,baseagree,direction],[corr,pcs,agree,directions],full,weights,fall,res
def main(u,k):
 R,M,X,idx,names,starts,ends,roster,W=load(u)
 nw,nc=W.shape;state=np.full((4,nw,nc),np.nan,np.float32);base=np.full((4,nw),np.nan,np.float32)
 fc=np.full((nw,nc),np.nan,np.float32);fn=fc.copy();count=[];falltotal=0;maxerr=0
 for j,b in enumerate(ends):
  a=b-k+1
  if a<0:continue
  raw=X[a:b+1];sd=np.std(raw,axis=0,ddof=1);member=roster[b];valid=member&np.isfinite(raw).all(axis=0)&(sd>1e-12);ids=np.flatnonzero(valid);n=len(ids)
  if n<10 or n<.8*member.sum():continue
  bs,vs,w,Q,fall,res=compute_window(raw[:,ids],sd[ids]);falltotal+=fall;maxerr=max(maxerr,res)
  for t in range(4):state[t,j]=bs[t];state[t,j,ids]=vs[t];base[t,j]=bs[t]
  f,v=factor(W[j,ids],w,Q);fc[j]=f;fc[j,ids]=v
  if j+1<nw:
   f,v=factor(W[j+1,ids],w,Q);fn[j+1]=f;fn[j+1,ids]=v
  count.append((idx[b],n,int(member.sum()),fall))
  if j%500==0:print(u,k,j,n,flush=True)
 np.savez_compressed(f'{u}_{k}_state.npz',state=state,base=base,pc_current=fc,pc_next=fn,dates=idx[ends].to_numpy(),names=names.to_numpy(str))
 pd.DataFrame(count,columns=['date','complete_reference','roster','pca_fallbacks']).to_csv(f'{u}_{k}_state_coverage.csv',index=False)
 print('DONE',u,k,'fallbacks',falltotal,'max initial residual',maxerr,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))

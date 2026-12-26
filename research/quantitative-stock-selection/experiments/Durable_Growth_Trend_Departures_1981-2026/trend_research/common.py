from pathlib import Path
import pandas as pd,numpy as np,hashlib,json
from scipy.stats import rankdata, t as tdist
P=Path(__file__).resolve().parent;I=P/'inputs';O=P/'results';O.mkdir(exist_ok=True)
DIAG={'CALM','FNV','RGLD','OR','WPM','TPL'}
def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
 for manifest in ['derived_hashes.json','all_input_hashes.json']:
  if (I/manifest).exists():
   for f,h in json.loads((I/manifest).read_text()).items():assert sha(I/f)==h,f
def load(u):
 p=pd.read_parquet(I/('sp_prices.parquet' if u=='SP' else 'world_prices.parquet'));D=p.index;names=p.columns.to_numpy();A=np.ones(p.shape,bool)
 if u=='SP':
  A[:]=False;ix={t:i for i,t in enumerate(names)}
  for z in pd.read_parquet(I/'membership.parquet').itertuples():A[D.searchsorted(z.start):len(D) if pd.isna(z.end) else D.searchsorted(z.end),ix[z.ticker]]=True
 return D,names,p.to_numpy(),A
def fit(y,weights=None):
 # monthly or daily log-level regression including intercept; no extrapolation inputs.
 n=len(y);t=np.arange(n,dtype=float);w=np.ones(n)/n if weights is None else weights/weights.sum();tm=w@t;dy=t-tm
 # nonfinite columns remain nan
 mu=w@y;b=(w*dy)@y/np.sum(w*dy**2);return mu+b*(n-1-tm),b
def ic(x,y):
 ok=np.isfinite(x)&np.isfinite(y)
 if ok.sum()<10:return np.nan,int(ok.sum())
 a=rankdata(x[ok]);b=rankdata(y[ok]);return (np.corrcoef(a,b)[0,1] if a.std()>0 and b.std()>0 else np.nan),int(ok.sum())
def block_stats(x,block=5,seed=314):
 x=np.asarray(x);x=x[np.isfinite(x)];n=len(x)
 if n<max(8,2*block):return (x.mean() if n else np.nan,np.nan,np.nan,np.nan)
 rng=np.random.default_rng(seed);k=min(block,n);ix=(rng.integers(0,n,(1000,int(np.ceil(n/k)),1))+np.arange(k))%n;b=x[ix.reshape(1000,-1)[:,:n]].mean(1);m=x.mean();lo,hi=np.quantile(b,[.025,.975]);# centered null, two-sided empirical
 p=(1+sum(abs(b-m)>=abs(m)))/(len(b)+1)
 return m,lo,hi,p
def by(p):
 p=np.asarray(p,float);ok=np.isfinite(p);a=p[ok];n=len(a);idx=np.argsort(a);r=np.minimum.accumulate((a[idx]*n*np.sum(1/np.arange(1,n+1))/np.arange(1,n+1))[::-1])[::-1];out=np.full(len(p),np.nan);z=np.empty(n);z[idx]=np.minimum(r,1);out[ok]=z;return out

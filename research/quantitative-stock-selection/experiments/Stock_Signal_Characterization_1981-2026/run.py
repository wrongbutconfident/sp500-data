import os,sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy import signal,fft,ndimage
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
P=Path('inputs')
for f,h in json.loads((P/'manifest.json').read_text())['frozen_inputs'].items():
 assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h,f
DIAG={'CALM','RGLD','FNV','WPM','OR'}
BANDS=[(2,5,32),(5,21,64),(21,63,126),(63,126,252),(126,252,504),(252,504,1008)]
MODES=['raw_return','linear_level','linear_return','rolling_level','rolling_return','ew_level','ew_return','kalman_level','kalman_return']
LOOK=[2,3,5,10]; H=[1,3,5]; SEED=43162; PAIRS=384
def idxat(idx,y):return idx.searchsorted(pd.Timestamp(y,1,1))
def rho(a,b):
 ok=np.isfinite(a)&np.isfinite(b)
 if ok.sum()<10:return np.nan
 x=rankdata(a[ok]);y=rankdata(b[ok]);x-=x.mean();y-=y.mean()
 return np.dot(x,y)/np.sqrt(np.dot(x,x)*np.dot(y,y)) if np.any(x) and np.any(y) else np.nan
def preprocess(r):
 # r is daily log returns; first 252 days are warm-up. All filters use data through t.
 x=np.cumsum(r,axis=0);n,c=x.shape;t=np.arange(n,dtype=float)
 # trailing 252-day endpoint OLS; rolling sums use prefix cumulative sums
 k=252; ss=np.vstack([np.zeros((1,c)),np.cumsum(x,axis=0)]);st=np.vstack([np.zeros((1,c)),np.cumsum(x*t[:,None],axis=0)])
 start=np.maximum(0,np.arange(n)-k+1);cnt=np.arange(n)-start+1;tm=(np.arange(n)+start)/2
 sx=ss[np.arange(1,n+1)]-ss[start]; sxt=st[np.arange(1,n+1)]-st[start]
 slope=(sxt-tm[:,None]*sx)/np.maximum(1,cnt*(cnt**2-1)/12)[:,None]
 rolling=sx/cnt[:,None]+slope*(t-tm)[:,None]
 # exponentially weighted linear regression (half-life 126 sessions)
 a=2**(-1/126); ew=np.empty_like(x); es=np.empty_like(x)
 sw=sw1=sw2=0.;sy=np.zeros(c);sy1=np.zeros(c)
 # moments in age units, age grows by one each step
 for j in range(n):
  sw2=a*(sw2+2*sw1+sw);sw1=a*(sw1+sw);sw=a*sw+1
  sy1=a*(sy1+sy);sy=a*sy+x[j]
  b=(sy1-sw1*sy/sw)/max(1e-12,sw2-sw1**2/sw)
  ew[j]=sy/sw-b*sw1/sw;es[j]=-b
 # causal local linear trend Kalman (fixed process/measurement noise ratios)
 F=np.array([[1.,1.],[0.,1.]]);Q=np.diag([.001,1e-7]);cov=np.eye(2);state=np.stack([x[0],np.zeros(c)])
 kal=np.empty_like(x);ks=np.empty_like(x)
 for j in range(n):
  pred=F@state;pc=F@cov@F.T+Q;gain=pc[:,0]/(pc[0,0]+1)
  state=pred+gain[:,None]*(x[j]-pred[0]);cov=pc-np.outer(gain,pc[0]);kal[j]=state[0];ks[j]=state[1]
 return x,{'rolling':rolling,'ew':ew,'kalman':kal},{'rolling':slope,'ew':es,'kalman':ks}
def block(r,x,trend,slopes,start,end):
 # Conventional block OLS is a retrospective, endpoint-known diagnostic only.
 # Other residual levels use causal estimates; increments include previous-day filter state.
 y=x[start:end];t=np.arange(len(y),dtype=float);tc=t-t.mean()
 b=tc@y/np.dot(tc,tc);lin=y-y.mean(axis=0)-tc[:,None]*b
 growth={'mean_return':r[start:end].mean(axis=0)*252,'linear':b*252}
 modes={'raw_return':r[start:end],'linear_level':lin,'linear_return':r[start:end]-b}
 for key in trend:
  z=x-trend[key]
  modes[key+'_level']=z[start:end]
  modes[key+'_return']=z[start:end]-z[start-1:end-1] if start else np.vstack([np.zeros((1,z.shape[1])),np.diff(z[:end],axis=0)])
  growth[key]=slopes[key][end-1]*252
 return modes,growth
def make_pairs(n,ndiag,rng):
 a,b=np.triu_indices(n,1);pick=rng.choice(len(a),min(PAIRS,len(a)),replace=False);p=np.stack([a[pick],b[pick]],axis=1)
 # Every held-out name and extra market references compared with a fixed random 16 core names, and each other.
 if ndiag:
  peers=rng.choice(n,min(16,n),replace=False);extra=[(i,j) for i in range(n,n+ndiag) for j in peers]+[(i,j) for i in range(n,n+ndiag) for j in range(i+1,n+ndiag)]
  p=np.vstack([p,np.array(extra,dtype=int)])
 return p,len(p)-(len(extra) if ndiag else 0)
def pairvals(power,cross,coh,pa,pb):
 p1=power[pa];p2=power[pb];den=np.sqrt(p1*p2);z=cross/np.maximum(den,1e-30)
 return np.array([np.real(cross),np.real(z),np.abs(z)**2,np.angle(z),coh,-2*np.real(cross)/np.maximum(p1+p2,1e-30),p1,p2])
# columns: covariance, normalized in-phase covariance, band coherency, relative phase,
# mean frequency-specific magnitude-squared coherence, equal-weight cancellation, component powers.
def features(x,pairs,wave=True):
 n,c=x.shape;pa,pb=pairs.T;v=x-x.mean(axis=0);out={}
 # Ordinary covariance and volatility, no band; magnitude of time-domain correlation
 power=np.mean(v*v,axis=0);cross=np.mean(v[:,pa]*v[:,pb],axis=0)
 out[('ordinary','all')]=(power,pairvals(power,cross.astype(complex),(cross/np.sqrt(power[pa]*power[pb]))**2,pa,pb))
 # Fourier periodogram band powers; no single-periodogram coherence.
 z=fft.rfft(v*signal.windows.hann(n,sym=False)[:,None],axis=0);p=(np.abs(z)**2)/(n*np.sum(signal.windows.hann(n,sym=False)**2));p[1:-1]*=2
 f=fft.rfftfreq(n)
 for lo,hi,seg in BANDS:
  band=f'{lo}-{hi}d';mask=(f>=1/hi)&(f<1/lo if lo>2 else f<=1/lo)
  if n>=3*hi and mask.sum()>=2:out[('fourier',band)]=(p[mask].sum(axis=0),None)
  # Welch: integrate cross spectrum over a band, 3 or more 50%-overlapping segments
  hop=seg//2;starts=np.arange(0,n-seg+1,hop)
  if len(starts)>=3:
   fre=fft.rfftfreq(seg);m=(fre>=1/hi)&(fre<1/lo if lo>2 else fre<=1/lo)
   if m.sum()>=2:
    w=signal.windows.hann(seg,sym=False);blocks=np.stack([x[s:s+seg] for s in starts]).astype(np.float32)
    blocks-=blocks.mean(axis=1,keepdims=True)
    zz=fft.rfft(blocks*w[None,:,None].astype(np.float32),axis=1)[:,m,:]
    norm=1/(seg*np.sum(w*w));fac=np.full(m.sum(),2*norm);fac[fre[m]==.5]=norm
    ps=(np.abs(zz)**2).mean(axis=0)*fac[:,None];pow=ps.sum(axis=0)
    # chunk pairs to keep RAM bounded
    cr=[];cs=[]
    for j in range(0,len(pa),96):
     a=pa[j:j+96];b=pb[j:j+96]
     cxy=(zz[:,:,a]*zz[:,:,b].conj()).mean(axis=0)*fac[:,None];cr.append(cxy.sum(axis=0))
     pp=ps[:,a]*ps[:,b];ww=np.sqrt(pp)
     cs.append((np.abs(cxy)**2/np.maximum(pp,1e-30)*ww).sum(axis=0)/np.maximum(ww.sum(axis=0),1e-30))
    out[('welch',band)]=(pow,pairvals(pow,np.concatenate(cr),np.concatenate(cs),pa,pb))
  # Morlet: representative geometric-centre period, trim +/-3 sigma, local smoothing over two cycles.
  if wave:
   period=np.sqrt(lo*hi);sigma=6*period/(2*np.pi);radius=int(np.ceil(3*sigma));step=max(1,int(period/4))
   if n>=2*radius+int(4*period):
    tt=np.arange(-radius,radius+1);kernel=np.exp(1j*2*np.pi*tt/period)*np.exp(-.5*(tt/sigma)**2);kernel-=kernel.mean();kernel/=np.sqrt(np.sum(abs(kernel)**2))
    wav=signal.fftconvolve(v.astype(np.float32),kernel.astype(np.complex64)[:,None],mode='same',axes=0)[radius:n-radius:step]
    width=max(3,int(round(2*period/step)));q=abs(wav)**2
    pow=q.mean(axis=0);smooth=ndimage.uniform_filter1d(q,width,axis=0,mode='nearest')
    cr=[];cs=[]
    for j in range(0,len(pa),96):
     a=pa[j:j+96];b=pb[j:j+96];cp=wav[:,a]*wav[:,b].conj();cr.append(cp.mean(axis=0))
     sm=ndimage.uniform_filter1d(cp.real,width,axis=0,mode='nearest')+1j*ndimage.uniform_filter1d(cp.imag,width,axis=0,mode='nearest')
     cs.append(np.mean(abs(sm)**2/np.maximum(smooth[:,a]*smooth[:,b],1e-30),axis=0))
    out[('wavelet',band)]=(pow,pairvals(pow,np.concatenate(cr),np.clip(np.concatenate(cs),0,1),pa,pb))
 return out
def window(r,x,tr,sl,a,b,pairs,mode_names):
 modes,g=block(r,x,tr,sl,a,b);out={}
 for mode in mode_names:
  out[mode]=features(modes[mode].astype(np.float32),pairs,wave=mode=='raw_return' or mode.endswith('_level'))
 return out,g
def circ(a,b):
 ok=np.isfinite(a)&np.isfinite(b)
 if ok.sum()<10:return (np.nan,np.nan,np.nan)
 a=a[ok];b=b[ok];z=np.exp(1j*a);w=np.exp(1j*b)
 return np.mean(np.real(z*w.conj())),np.real(z.mean()*w.mean().conj()),np.mean(np.abs(np.angle(z*w.conj())))*180/np.pi
def evaluate(origin,L,h,universe,n,npair,pairs,a,b,ga,gb,complete):
 rows=[];pairrows=[]
 cp=complete[:n];pc=complete[pairs].all(axis=1)[:npair]
 indices=np.arange(n);pa,pb=pairs[:npair].T
 # future raw log growth and growth estimates persistence
 for name,values in ga.items():
  s=values[:n];y=gb['mean_return'][:n];same=gb[name][:n]
  rows.append((universe,origin,L,h,'growth',name,'all',int(cp.sum()),rho(s[cp],y[cp]),rho(s[cp],same[cp]),np.nan,np.nan))
 for mode,af in a.items():
  bf=b[mode]
  # spectrum shape compositional similarity across bands common to both horizons
  for typ in ['fourier','welch','wavelet']:
   common=[k for k in af if k in bf and k[0]==typ]
   if len(common)>=2:
    u=np.stack([af[k][0][:n] for k in common]);v=np.stack([bf[k][0][:n] for k in common])
    u=u/np.maximum(u.sum(axis=0),1e-30);v=v/np.maximum(v.sum(axis=0),1e-30)
    # similarity relative to random stock identity (cyclic shift on alphabetical list)
    uc=u[:,cp];vc=v[:,cp];sim=1-.5*np.abs(uc-vc).sum(axis=0)
    null=1-.5*np.abs(uc-np.roll(vc,1,axis=1)).sum(axis=0)
    rows.append((universe,origin,L,h,mode,typ,'shape',int(cp.sum()),np.mean(sim),np.mean(null),np.mean(sim-null),len(common)))
  for k,(p,va) in af.items():
   if k not in bf:continue
   typ,band=k;q,vb=bf[k]
   s=np.sqrt(np.maximum(p[:n],0));y=np.sqrt(np.maximum(q[:n],0))
   rawp=b['raw_return'][('ordinary','all')][0][:n]
   rows.append((universe,origin,L,h,mode,typ,band,int(cp.sum()),rho(s[cp],y[cp]),rho(s[cp],np.sqrt(rawp[cp])),np.nan,np.nan))
   if va is None or vb is None:continue
   aa=va[:,:npair][:,pc];bb=vb[:,:npair][:,pc]
   # historical band amplitude-matching weights, fixed in the future window
   w1=np.sqrt(aa[7]);w2=np.sqrt(aa[6])
   cancel=-2*w1*w2*bb[0]/np.maximum(w1*w1*bb[6]+w2*w2*bb[7],1e-30)
   base=a['raw_return'][('ordinary','all')][1][:,:npair][:,pc]
   rawfuture=b['raw_return'][('ordinary','all')][1][:,:npair][:,pc]
   # actual future band cancellation, not merely same filtered residual phase
   phase,phase_null,err=circ(aa[3],bb[3])
   # sign and strength of phase persistence after accounting for common positive phase.
   # compare weighted anti-phase score vs raw daily correlation on identical pairs.
   score=-np.cos(aa[3])*np.sqrt(np.maximum(aa[2],0))
   top=max(1,int(np.ceil(len(score)*.1)));i=np.argsort(-score,kind='stable')[:top];j=np.argsort(base[1],kind='stable')[:top]
   pairrows.append((universe,origin,L,h,mode,typ,band,len(score),rho(aa[0],bb[0]),rho(aa[1],bb[1]),rho(aa[4],bb[4]),phase,phase_null,err,rho(score,cancel),rho(-base[1],cancel),rho(-base[0],cancel),rho(-aa[1],-rawfuture[1]),np.mean(cancel[i]),np.mean(cancel[j]),np.mean(cancel),np.mean(aa[4]),np.mean(bb[4]),np.mean(aa[3]**2)**.5,np.mean(np.cos(aa[3])<0),np.mean(np.cos(bb[3])<0)))
 return rows,pairrows
def main(uname,loyear=1981,hiyear=2026):
 R=pd.read_parquet(P/('sp500_returns.parquet' if uname=='SP500' else 'world_returns.parquet')).sort_index(axis=1)
 M=pd.read_parquet(P/'membership.parquet');B=pd.read_parquet(P/'benchmark_returns.parquet')
 idx=R.index;names=R.columns;X=R.to_numpy(float);records=[];pr=[];coverage=[];last=[];diag=[]
 for y in range(loyear,hiyear+1):
  a=idxat(idx,y);p=idxat(idx,y-11);e=idxat(idx,min(2026,y+5))
  if a-p<2600:continue
  past=X[p:a];valid=np.isfinite(past).all(axis=0)&(np.std(past,axis=0)>0)
  eligible=valid&~names.isin(DIAG)
  if uname=='SP500':
   dt=idx[a];roster=set(M.loc[(M.start<=dt)&(M.end.isna()|(M.end>dt)),'ticker']);eligible&=names.isin(roster)
  ids=np.flatnonzero(eligible);n=len(ids)
  if n<10:continue
  di=np.flatnonzero(valid&names.isin(DIAG)) if uname!='SP500' else np.array([],dtype=int)
  ids=np.r_[ids,di];ns=names[ids].tolist();rr=X[p:e,ids]
  # Add reference cohort mean only for diagnostic comparisons; no diagnostic input.
  if uname!='SP500':
   cohort=np.nanmean(rr[:,:n],axis=1);rr=np.column_stack([rr,cohort]);ns+=['World84_cohort']
  rng=np.random.default_rng(SEED+y);pairs,npair=make_pairs(n,len(ns)-n,rng)
  r=np.log1p(np.nan_to_num(rr,nan=0));x,tr,sl=preprocess(r)
  fut={}
  for h in H:
   if y+h>2026:continue
   end=idxat(idx,y+h)-p;complete=np.isfinite(rr[a-p:end]).all(axis=0)
   fut[h]=(*window(r,x,tr,sl,a-p,end,pairs,MODES),complete)
   coverage.append((uname,y,h,n,int(complete[:n].sum()),npair,int(complete[pairs[:npair]].all(axis=1).sum())))
  for L in LOOK:
   start=idxat(idx,y-L)-p;aa,ga=window(r,x,tr,sl,start,a-p,pairs,MODES)
   for h,(bb,gb,complete) in fut.items():
    r1,r2=evaluate(y,L,h,uname,n,npair,pairs,aa,bb,ga,gb,complete);records+=r1;pr+=r2
   if y==2026:
    for mode,af in aa.items():
     for (typ,band),(pow,v) in af.items():
      last.extend((uname,y,L,mode,typ,band,ns[j],float(pow[j]),j>=n) for j in range(len(ns)))
      if v is not None and len(ns)>n:
       for j in range(npair,len(pairs)):
        i,k=pairs[j];diag.append((uname,y,L,mode,typ,band,ns[i],ns[k],*v[:,j]))
  if y%5==0 or y==2026:print(uname,y,len(records),len(pr),flush=True)
 prefix=f'{uname}_{loyear}_{hiyear}'
 pd.DataFrame(records,columns=['universe','origin','lookback','horizon','mode','estimator','band','n','ic_or_similarity','ic_raw_vol_or_null','shape_lift','n_bands']).to_parquet(prefix+'_stock.parquet',index=False)
 pd.DataFrame(pr,columns=['universe','origin','lookback','horizon','mode','estimator','band','n','cov_ic','corr_ic','coherence_ic','phase_alignment','phase_null','phase_error_deg','cancel_ic','raw_corr_cancel_ic','raw_cov_cancel_ic','band_corr_raw_corr_ic','top_cancel','raw_top_cancel','all_cancel','past_coherence','future_coherence','past_phase_rms','past_antiphase_fraction','future_antiphase_fraction']).to_parquet(prefix+'_pair.parquet',index=False)
 pd.DataFrame(coverage,columns=['universe','origin','horizon','eligible','complete','pairs','complete_pairs']).to_csv(prefix+'_coverage.csv',index=False)
 pd.DataFrame(last,columns=['universe','origin','lookback','mode','estimator','band','ticker','power','diagnostic']).to_parquet(prefix+'_latest.parquet',index=False)
 pd.DataFrame(diag,columns=['universe','origin','lookback','mode','estimator','band','ticker_a','ticker_b','covariance','corr','band_coherence','phase','coherence','cancellation','power_a','power_b']).to_parquet(prefix+'_diagnostic.parquet',index=False)
 print('FINISHED',prefix,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

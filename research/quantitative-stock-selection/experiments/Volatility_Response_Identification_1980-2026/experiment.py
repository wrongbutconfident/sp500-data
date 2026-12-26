"""Ordinary volatility-response identification. Monthly nonoverlapping outcomes; causal forecasts."""
from pathlib import Path
import hashlib,json,platform
import numpy as np,pandas as pd,pyarrow,scipy
from scipy.stats import rankdata
O=Path(__file__).resolve().parent/'results';ROOT=O.parent.parent
EPS=1e-12
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def div(a,b):
 with np.errstate(divide='ignore',invalid='ignore'):return np.asarray(a)/b
def log(a):
 with np.errstate(divide='ignore',invalid='ignore'):return np.where(a>EPS,np.log(a),np.nan)
def moments(x,y,nmin,mask=True):
 g=np.isfinite(x)&np.isfinite(y)&mask;n=g.sum(0);xx=np.where(g,x,0);yy=np.where(g,y,0)
 mx=div(xx.sum(0),n);my=div(yy.sum(0),n)
 a=np.where(g,x-mx,0);b=np.where(g,y-my,0)
 vx=div((a*a).sum(0),n-1);vy=div((b*b).sum(0),n-1);cv=div((a*b).sum(0),n-1)
 ok=(n>=nmin)&(vx>EPS)&(vy>EPS)
 return [np.where(ok,v,np.nan) for v in (np.sqrt(vx*252),np.sqrt(vy*252),div(cv,vy),div(cv,np.sqrt(vx*vy)),cv*252,np.sqrt(np.maximum(0,vx-div(cv**2,vy))*252))]
def regress(y,x,min_n):
 # Common predictors, per-security missing rows. Vectorized normal equations with tiny diagonal ridge for numerical stability.
 x=np.asarray(x,float);y=np.asarray(y,float);n,p=x.shape
 g=np.isfinite(y)&np.isfinite(x).all(1)[:,None];N=g.sum(0)
 Y=np.where(g,y,0);X=np.where(np.isfinite(x),x,0)
 Q=np.einsum('ti,tj,tk->kij',X,X,g,optimize=True);q=np.einsum('ti,tk->ki',X,Y,optimize=True)
 Q+=np.eye(p)[None,:,:]*1e-10
 z=np.linalg.solve(Q,q[...,None])[...,0];z[N<min_n]=np.nan
 mu=div(Y.sum(0),N);return z,mu,N
def regress_per(y,x,z,min_n):
 # AR1 or ARX with stock-specific lag x and common market lag z.
 cols=[np.ones_like(x),x]
 if z is not None:cols.append(np.broadcast_to(z[:,None],x.shape))
 A=np.stack(cols,axis=2);g=np.isfinite(y)&np.isfinite(A).all(2);N=g.sum(0);A=np.where(g[:,:,None],A,0);Y=np.where(g,y,0)
 Q=np.einsum('tki,tkj->kij',A,A);q=np.einsum('tki,tk->ki',A,Y)
 Q+=np.eye(A.shape[2])[None,:,:]*1e-10
 b=np.linalg.solve(Q,q[...,None])[...,0];b[N<min_n]=np.nan;return b
def ic(x,y):
 if len(x)<10:return np.nan
 a=rankdata(x);b=rankdata(y);a-=a.mean();b-=b.mean();d=np.linalg.norm(a)*np.linalg.norm(b)
 return np.dot(a,b)/d if d>0 else np.nan
def fit_fingerprint(Y,X,min_n):
 # monthly levels, change elasticity, asymmetric change slopes, and residual persistence
 b,mu,n=regress(Y,np.c_[np.ones(len(X)),X],min_n)
 dy=np.diff(Y,axis=0);dx=np.diff(X)
 delta,_,_=regress(dy,np.c_[np.ones(len(dx)),dx],min_n-1)
 asym,_,_=regress(dy[1:],np.c_[np.ones(len(dx)-1),np.maximum(dx[1:],0),np.minimum(dx[1:],0),dx[:-1]],min_n-2)
 err=Y-b[:,0]-X[:,None]*b[:,1]
 r=regress_per(err[1:],err[:-1],None,min_n-1)
 return dict(intercept=b[:,0],elasticity=b[:,1],change_elasticity=delta[:,1],rising_change=asym[:,1],falling_change=asym[:,2],lag_change=asym[:,3],residual_persistence=r[:,1],monthly_mean=mu,n=n)
def event_beta_history(L,dates,names):
 # Exact previous completed broad-window event observations known at origin, by polarity.
 lookup={s:i for i,s in enumerate(names)};out={}
 z=L[(L.scope=='market')&L.member_at_start&L.beta.notna()].copy()
 for d in dates:
  old=z[(z.end<=d)&(z.end>d-pd.DateOffset(years=5))]
  a=np.full((2,len(names)),np.nan)
  for k,sign in enumerate([-1,1]):
   q=old[old.direction==sign].groupby('ticker').beta.agg(['mean','count'])
   q=q[q['count']>=2];ids=[lookup[t] for t in q.index];a[k,ids]=q['mean']
  out[d]=a
 return out
def main():
 base=ROOT/'coord/inputs';manifest=json.loads((base/'manifest.json').read_text())
 for f,h in manifest.items():assert sha(base/f)==h
 fp=ROOT/'mdri/results/fingerprints.parquet';assert sha(fp)=='5976071ddfbca9668be9eacf40d971673d17f0f0bf2d913981c81b53cd753c2d'
 R=pd.read_parquet(base/'sp500_returns.parquet');D=R.index;names=np.array(R.columns);N=len(names)
 X=log(1+R.to_numpy());X[np.isinf(X)]=np.nan # log(1+r), zero/negative price factor missing
 # log() helper is for positive levels; log(1+r)=0 is a valid return, preserved.
 B=pd.read_parquet(base/'benchmark_returns.parquet').reindex(D);M=log(1+B.equal.to_numpy())[:,None]
 mem=pd.read_parquet(base/'membership.parquet');mp={t:i for i,t in enumerate(names)}
 active=np.zeros((len(D),N),bool)
 for m in mem.itertuples():
  if m.ticker in mp:active[D.searchsorted(m.start):len(D) if pd.isna(m.end) else D.searchsorted(m.end),mp[m.ticker]]=True
 ends=np.flatnonzero(D.to_period('M')[1:]!=D.to_period('M')[:-1]);starts=np.r_[0,ends[:-1]+1] # drop incomplete final December 2026
 # non-overlapping monthly observations of volatility, references, and residual vol.
 V=[];MV=[];RES=[];monthly=[]
 for a,b in zip(starts,ends):
  r=X[a:b+1];m=M[a:b+1];n=b-a+1;min_n=max(15,int(np.ceil(.9*n)))
  v,mv,beta,corr,cov,res=moments(r,m,min_n)
  V.append(v);RES.append(res)
  MV.append(np.std(m,ddof=1)*np.sqrt(252) if np.isfinite(m).all() else np.nan)
 V=np.array(V);RES=np.array(RES);MV=np.array(MV);Y=log(V);Z=log(MV)
 origins=[D[ends[j-1]] for j in range(60,len(ends)) if D[ends[j]].year>=1980]
 L=pd.read_parquet(fp,columns=['scope','member_at_start','beta','ticker','direction','end'])
 EB=event_beta_history(L,origins,names)
 rows=[]
 for j in range(60,len(ends)):
  a,b=starts[j],ends[j];d=D[ends[j-1]];target=D[b]
  if target.year<1980:continue
  ids=np.flatnonzero(active[ends[j-1]]);hist=X[max(0,a-252):a,ids];mh=M[max(0,a-252):a]
  v,mv,beta,corr,cov,res=moments(hist,mh,227)
  up=moments(hist,mh,40,mh>0)[2];down=moments(hist,mh,40,mh<0)[2]
  h=Y[j-60:j,ids];z=Z[j-60:j];f=fit_fingerprint(h,z,36)
  ar=regress_per(h[1:],h[:-1],None,35);arx=regress_per(h[1:],h[:-1],z[:-1],35)
  last=h[-1];stat=log(v);mean=f['monthly_mean'];el=f['elasticity'];it=f['intercept']
  # Forecast market vol by last completed month; oracle conditions on target realized market volatility, not tradable.
  pred_m=MV[j-1];oracle_m=MV[j]
  ed,eu=EB[d][:,ids];event=(ed+eu)/2
  def beta_pred(b,m):
   return log(np.sqrt(res**2+(b*m)**2))
  ordinary=beta_pred(beta,pred_m);ordinary_oracle=beta_pred(beta,oracle_m)
  # Fixed joint forecast = arithmetic mean in log space of volatility elasticity and directional event-beta decomposition.
  event_mix=(event+beta)/2;ev=beta_pred(event_mix,pred_m);ev_oracle=beta_pred(event_mix,oracle_m)
  elastic=it+el*Z[j-1];elastic_oracle=it+el*Z[j]
  frame=pd.DataFrame(dict(origin=d,target=target,year=target.year,ticker=names[ids],actual=Y[j,ids],actual_residual=log(RES[j,ids]),market_vol=MV[j],lag_market_vol=pred_m,
   baseline252=stat,baseline63=log(moments(hist[-63:],mh[-63:],57)[0]),baseline21=last,baseline_mean60=mean,elastic=elastic,ar1=ar[:,0]+ar[:,1]*last,arx=arx[:,0]+arx[:,1]*last+arx[:,2]*Z[j-1],beta_model=ordinary,beta_oracle=ordinary_oracle,elastic_oracle=elastic_oracle,ordinary_joint=(elastic+ordinary)/2,event_beta_model=ev,joint=(elastic+ev)/2,joint_oracle=(elastic_oracle+ev_oracle)/2,
   beta_model_resid=res,beta=beta,corr=corr,cov=cov,up_beta=up,down_beta=down,event_down_beta=ed,event_up_beta=eu,ar_persistence=ar[:,1],market_lag_coeff=arx[:,2],**f))
  # Future 36 months for persistence, never used as predictive feature. Exclude incomplete target beyond 2025 in evaluation.
  if j+36<=len(ends):
   fut=fit_fingerprint(Y[j:j+36,ids],Z[j:j+36],24)
   for k in ['elasticity','change_elasticity','rising_change','falling_change','lag_change','residual_persistence']:frame['future_'+k]=fut[k]
   frame['future_end']=D[ends[j+35]]
  rows.append(frame)
  if target.month==1 and target.year%10==0: print('origins through',target.date(),flush=True)
 out=pd.concat(rows,ignore_index=True);assert not out.duplicated(['origin','ticker']).any();assert (out.origin<out.target).all()
 out.to_parquet(O/'monthly_fingerprints.parquet',index=False,compression='zstd')
 pd.DataFrame(dict(month_end=D[ends],market_vol=MV)).to_csv(O/'market_volatility.csv',index=False)
 json.dump(dict(sources=manifest,mdri_fingerprints_sha256=sha(fp),rows=len(out),origins=out.origin.nunique(),observed=int(out.actual.notna().sum()),first=str(out.origin.min()),last=str(out.target.max()),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,pyarrow=pyarrow.__version__)),open(O/'audit.json','w'),indent=2)
if __name__=='__main__':main()

from common import *
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
MODELS=['rolling5','slow5','multiscale','frozen_year']
REGIMES=['broad_fixed','low20','low10','highsync_down']
H=[1,3,5];W=[3,5,10]
def loo(v,active,remove,threshold=0):
 # v = SP array, remove = mapped SP id or -1 per combined target.
 idx=np.flatnonzero(active&np.isfinite(v));n=len(idx);out=np.full(len(remove),np.nan);b=out.copy();avg=out.copy()
 if n<30:return out,b,avg
 s=idx[np.argsort(v[idx],kind='stable')];vals=v[s];rank=np.full(len(v),-1);rank[s]=np.arange(n);r=np.where(remove>=0,rank[np.maximum(remove,0)],-1);has=r>=0
 out[:]=np.median(vals);b[:]=(vals<threshold).mean();avg[:]=vals.mean()
 # median of n-1 after deletion, exact mapping of order positions
 j=(n-2)//2;k=(n-1)//2
 out[has]=(vals[j+(r[has]<=j)]+vals[k+(r[has]<=k)])/2
 deleted=v[remove[has]]
 b[has]=((vals<threshold).sum()-(deleted<threshold))/(n-1);avg[has]=(vals.sum()-deleted)/(n-1)
 return out,b,avg
def sync_loo(x,active,remove):
 good=active&np.isfinite(x).all(0)&(np.nan_to_num(x).std(0)>1e-12);idx=np.flatnonzero(good);n=len(idx);out=np.full(len(remove),np.nan)
 if n<30:return out
 z=x[:,idx];z-=z.mean(0);z/=np.sqrt((z*z).sum(0));s=z.sum(1);ss=s@s
 out[:]=(ss-n)/(n*(n-1));r=np.full(x.shape[1],-1);r[idx]=np.arange(n);r1=np.where(remove>=0,r[np.maximum(remove,0)],-1);has=r1>=0
 z1=z[:,r1[has]];out[has]=(ss-2*s@z1+1-(n-1))/((n-1)*(n-2));return out
def panel():
 D,sp,P,A=load('SP');D2,world,Q,B=load('World');assert D.equals(D2)
 ix=np.r_[np.flatnonzero(D.month[:-1]!=D.month[1:]),len(D)-1];ix=ix[D[ix].to_period('M')<pd.Period('2026-12','M')];dates=D[ix];n=len(sp);names=np.r_[sp,np.char.add('W:',world.astype(str))];p=np.log(np.c_[P[ix],Q[ix]]);active=np.c_[A[ix],B[ix]];prior=np.vstack([np.zeros((1,len(names)),bool),active[:-1]])
 base=prior[:,:n]&~np.isin(sp,list(DIAG))[None,:];mapping={t:i for i,t in enumerate(sp)};remove=np.array([mapping.get(t.removeprefix('W:'),-1) for t in names]);r=np.vstack([np.full((1,len(names)),np.nan),np.diff(p,axis=0)])
 slopes={l:np.full_like(p,np.nan) for l in [3,5,7,10]};pred={l:np.full_like(p,np.nan) for l in slopes};slow=np.full_like(p,np.nan);slowb=slow.copy();frozen=slow.copy();frozenb=slow.copy()
 for t in range(36,len(p)):
  for l in slopes:
   k=l*12
   if t<k:continue
   e,b=fit(p[t-k:t]);slopes[l][t]=b;pred[l][t]=e+b
  if t>=60:
   e,b=fit(p[t-60:t],np.exp2((np.arange(60)-59)/24));slow[t]=e+b;slowb[t]=b
   if dates[t].month==1 or t==60:
    anchor,fb=fit(p[t-60:t]);origin=t
   frozen[t]=anchor+fb*(t-origin+1);frozenb[t]=fb
 fits={'rolling5':(pred[5],slopes[5]),'slow5':(slow,slowb),'multiscale':(sum(pred.values())/4,sum(slopes.values())/4),'frozen_year':(frozen,frozenb)}
 refret=np.stack([loo(r[t,:n],base[t],remove)[2] for t in range(len(p))]);allout={}
 for model,(prediction,slope) in fits.items():
  eps=p-prediction;delta=np.vstack([np.full((1,len(names)),np.nan),np.diff(eps,axis=0)]);innov=r-slope
  med=np.full_like(p,np.nan);breadth=med.copy();sync=med.copy()
  for t in range(len(p)):
   med[t],breadth[t],_=loo(eps[t,:n],base[t],remove)
   if t>=12:sync[t]=sync_loo(delta[t-11:t+1,:n],base[t],remove)
  # trailing thresholds strictly before current obs, per stock LOO. minimum 36 of 60 months.
  def quant(x,q):return pd.DataFrame(x).rolling(60,min_periods=36).quantile(q).shift().to_numpy()
  regimes={'broad_fixed':(med<=-.10)&(breadth>=.65),'low20':(med<=quant(med,.2))&(breadth>=.55),'low10':(med<=quant(med,.1))&(breadth>=.55),'highsync_down':(sync>=quant(sync,.8))&(med<0)&(breadth>=.55)}
  allout[model]=(eps,delta,innov,med,breadth,sync,regimes,slope)
 return D,dates,names,n,p,active,prior,r,refret,allout
def moments(x,ref,mask):
 ok=mask&np.isfinite(x)&np.isfinite(ref);n=ok.sum(0);x1=np.where(ok,x,0);y1=np.where(ok,ref,0);sx=x1.sum(0);sy=y1.sum(0);den=np.maximum(n,1);cov=(x1*y1).sum(0)-sx*sy/den;vx=(x1*x1).sum(0)-sx*sx/den;vy=(y1*y1).sum(0)-sy*sy/den
 return np.where((n>=12)&(vy>0),cov/vy,np.nan),np.where((n>=12)&(vx>0)&(vy>0),cov/np.sqrt(vx*vy),np.nan)
def mean_mask(x,mask,num=4):
 ok=mask&np.isfinite(x);n=ok.sum(0);return np.where(n>=num,np.where(ok,x,0).sum(0)/np.maximum(n,1),np.nan),n
def measures(x,reg,eps,delta,innov,med):
 vals={}
 for k,z in [('level',eps),('change',delta),('innovation',innov),('absolute',x),('positive_abs',np.where(np.isfinite(x),x>0,np.nan)),('above_trend',np.where(np.isfinite(eps),eps>0,np.nan)),('positive_innov',np.where(np.isfinite(innov),innov>0,np.nan))]:
  vals[k],n=mean_mask(z,reg)
 beta,corr=moments(delta,med,reg);vals['neg_disturb_beta']=-beta;vals['neg_disturb_corr']=-corr
 # severity slope uses level vs market level, with same admissible adverse months
 beta,corr=moments(eps,med,reg);vals['neg_level_beta']=-beta
 return vals,mean_mask(x,reg)[1]
def annual(panel):
 D,dates,names,n,p,A,prior,r,ref,models=panel;rows=[];stocks=[];idx=np.arange(len(names));notdiag=~np.isin(np.array([x.removeprefix('W:') for x in names]),list(DIAG))
 # common validation targets: same monthly broad_fixed rolling5 regime for every past signal. 
 eps,delta,innov,med,br,sy,reg,b=models['rolling5'];targetreg=reg['broad_fixed']
 for y in range(1981,2027):
  t=np.searchsorted(dates,np.datetime64(f'{y}-01-01'));eligible=prior[t] if t<len(dates) else A[-1];eligible=eligible&np.isfinite(p[t-1]);spok=eligible&(idx<n)&notdiag;wok=eligible&(idx>=n)
  # prior 3/5/10 year historical data plus target. Past current membership required only at origin, not each training observation.
  for h in H:
   if y+h>2026:continue
   end=np.searchsorted(dates,np.datetime64(f'{y+h}-01-01'));f=slice(t,end)
   target={};target['abs'],nn=mean_mask(r[f],targetreg[f],num=2);target['innovation'],_=mean_mask(innov[f],targetreg[f],num=2);target['level'],_=mean_mask(eps[f],targetreg[f],num=2);target['positive'],_=mean_mask(np.where(np.isfinite(r[f]),r[f]>0,np.nan),targetreg[f],num=2)
   # downside covariance risk proxy: negative cov vs LOO actual market on common adverse months.
   mask=targetreg[f]&np.isfinite(r[f])&np.isfinite(ref[f]);nn1=mask.sum(0);den=np.maximum(1,nn1);rx=np.where(mask,r[f],0);ry=np.where(mask,ref[f],0);target['neg_cov']=np.where(nn1>=4,-((rx*ry).sum(0)-rx.sum(0)*ry.sum(0)/den)/np.maximum(1,nn1-1),np.nan)
   for w in W:
    if t<w*12:continue
    past=slice(t-w*12,t);x=r[past];m=ref[past];full=np.isfinite(x).all(0);bet,cor=moments(x,m,np.ones(x.shape,bool));score={'ordinary_neg_beta':-bet,'ordinary_neg_corr':-cor}
    # Prior adverse and synchronization concepts, frequency-matched monthly controls; no tuning.
    cutoff=np.nanquantile(m,.1,axis=0);adverse=m<=cutoff;score['market_bottom10_abs'],_=mean_mask(x,adverse)
    cut=np.nanquantile(sy[past],.8,axis=0);q=(sy[past]>=cut)&(m<0);bt,co=moments(x,m,q);score['sync_neg_corr']=-co
    for model,(e,de,iv,me,brd,ss,rr,beta) in models.items():
     for regime in REGIMES:
      sc,num=measures(x,rr[regime][past],e[past],de[past],iv[past],me[past])
      for metric,v in sc.items():score[f'{model}|{regime}|{metric}']=v
    for un,ok in [('SP',spok),('World',wok&notdiag)]:
     ok=ok&full
     keys=list(score);vv=np.stack([score[k][ok] for k in keys]);baseline=score['ordinary_neg_beta'][ok]
     for tar,z in target.items():
      zz=z[ok];good=np.isfinite(vv)&np.isfinite(zz)[None,:]&np.isfinite(baseline)[None,:]
      a=rankdata(np.where(good,vv,np.nan),axis=1,nan_policy='omit')
      b=rankdata(np.where(good,zz[None,:],np.nan),axis=1,nan_policy='omit')
      c=rankdata(np.where(good,baseline[None,:],np.nan),axis=1,nan_policy='omit')
      def rc(x,y):
       xx=x-np.nanmean(x,axis=1,keepdims=True);yy=y-np.nanmean(y,axis=1,keepdims=True)
       return np.nansum(xx*yy,axis=1)/np.sqrt(np.nansum(xx*xx,axis=1)*np.nansum(yy*yy,axis=1))
      nobs=good.sum(1);av=rc(a,b);bv=rc(c,b);av[nobs<10]=np.nan;bv[nobs<10]=np.nan
      rows.extend((un,y,w,h,k,tar,int(ct),ai,bi) for k,ct,ai,bi in zip(keys,nobs,av,bv))
    if w==5 and h==1:
     for j in np.flatnonzero(eligible&~notdiag):
      for k,v in score.items():stocks.append((y,names[j],k,v[j],target['abs'][j],target['innovation'][j],target['level'][j]))
  if y%5==0:print('response',y,flush=True)
 pd.DataFrame(rows,columns=['universe','origin','lookback','horizon','method','target','n','ic','matched_beta_ic']).to_parquet(O/'response_origin.parquet',index=False)
 pd.DataFrame(stocks,columns=['origin','ticker','method','score','future_abs','future_innovation','future_level']).to_csv(O/'heldout_diagnostics.csv',index=False)
def episode(panel):
 D,dates,names,n,p,A,prior,r,ref,models=panel
 rows=[];episodes=[];diag=[];ix=np.arange(len(names));notdiag=~np.isin(np.array([x.removeprefix('W:') for x in names]),list(DIAG))
 # common onset dates use heldouts-excluded reference median of exact LOO medians (nearly full-market median).
 for model,(eps,delta,innov,med,br,syn,reg,sl) in models.items():
  m=np.nanmedian(med[:,:n],1);b=np.nanmedian(br[:,:n],1);s=(m<=-.10)&(b>=.65)&(dates.year>=1981);starts=np.flatnonzero(s&~np.r_[False,s[:-1]])
  for t in starts:
   e=t
   while e+1<len(s) and s[e+1]:e+=1
   if e==len(s)-1:continue # endpoint censored
   # pre-onset fitted 5yr slope, frozen over episode; actual cumulative log return and excess over prior trend
   if t<60:continue
   anchor,bs=fit(p[t-60:t]);pred=anchor+bs*(e-t+1);absolute=p[e]-p[t-1];adj=p[e]-pred;fromstart=absolute-bs*(e-t+1)
   epok=prior[t]&reg['broad_fixed'][t]&np.isfinite(p[t-1]);peak=t+np.nanargmin(m[t:e+1]);episodes.append((model,str(dates[t].date()),str(dates[e].date()),e-t+1,float(m[peak]),float(b[t])))
   for j in np.flatnonzero(epok):
    path=p[t:e+1,j]-(anchor[j]+bs[j]*np.arange(1,e-t+2));above=np.flatnonzero(path>0);delay=int(above[0]) if len(above) else -1;persist=float((path[np.isfinite(path)]>0).mean()) if np.isfinite(path).any() else np.nan
    rows.append((model,dates[t],dates[e],names[j],notdiag[j],absolute[j],fromstart[j],adj[j],persist,delay,bool(np.isfinite(p[e,j])),bool((~A[t:e+1,j]).any())))
 pd.DataFrame(episodes,columns=['model','start','end','months','min_market_residual','onset_breadth']).to_csv(O/'episodes.csv',index=False)
 pd.DataFrame(rows,columns=['model','start','end','ticker','development_allowed','log_absolute','log_growth_adjusted','frozen_level','positive_residual_frequency','first_above_month','endpoint_observed','membership_exit']).to_parquet(O/'episode_stock_results.parquet',index=False)
def output_state(pan):
 _,dates,names,n,p,A,prior,r,ref,models=pan;z=[]
 for model,(e,de,iv,me,br,sy,reg,b) in models.items():
  for t,d in enumerate(dates):
   z.append((model,d,np.nanmedian(me[t,:n]),np.nanmedian(br[t,:n]),np.nanmedian(sy[t,:n]),int(np.isfinite(e[t,:n])[prior[t,:n]].sum()),*[float(np.mean(rr[t,:n][prior[t,:n]])) if prior[t,:n].sum() else np.nan for rr in reg.values()]))
 pd.DataFrame(z,columns=['model','date','median_residual','breadth','pairwise_change_corr','coverage',*REGIMES]).to_csv(O/'market_states.csv',index=False)
if __name__=='__main__':
 verify();pan=panel();output_state(pan);episode(pan);annual(pan)

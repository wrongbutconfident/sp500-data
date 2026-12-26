from build import *
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
K=[5,21,63,252];L=[2,3,5,10];H=[1,3,5];Q=[.05,.1,.2,.5];REG=['all','up','down']
MET=['neg_corr','neg_beta','neg_cov','neg_pc_beta','neg_pc_corr','risk_reduction','delta_corr','delta_cov']
def idxat(idx,y):return idx.searchsorted(pd.Timestamp(y,1,1))
def mom(x,m,mask):
 mask=mask&np.isfinite(x)&np.isfinite(m);n=mask.sum(axis=0)
 a=np.where(mask,x,0).sum(axis=0)/n;b=np.where(mask,m,0).sum(axis=0)/n
 xx=np.where(mask,x-a,0);mm=np.where(mask,m-b,0)
 vx=np.sum(xx**2,axis=0)/n;vm=np.sum(mm**2,axis=0)/n;cv=np.sum(xx*mm,axis=0)/n
 return n,a,b,vx,vm,cv
def measure(x,m,p,mask,rest):
 n,a,b,vx,vm,cv=mom(x,m,mask);pn,_,_,px,pv,pc=mom(x,p,mask)
 nr,_,_,rx,rm,rc=mom(x,m,rest)
 corr=cv/np.sqrt(vx*vm);beta=cv/vm;risk=(1-.99**2)*vm-.01**2*vx-2*.99*.01*cv
 out=np.array([-corr,-beta,-cv,-pc/pv,-pc/np.sqrt(px*pv),risk,rc/np.sqrt(rx*rm)-corr,rc-cv])
 out[:,n<8]=np.nan;out[3:5,pn<8]=np.nan;out[6:,nr<8]=np.nan
 return out,n,a
def masks(s,d,q,reg):
 # Threshold from full historical/completed forward distribution, then intersect sign.
 good=np.isfinite(s);nn=good.sum(axis=0);k=np.maximum(1,np.floor(nn*q).astype(int))
 order=np.argsort(np.where(good,s,-np.inf),axis=0,kind='stable')
 rank=np.empty_like(order);np.put_along_axis(rank,order,np.arange(len(s))[:,None],axis=0)
 high=good&(rank>=len(s)-k);direction=np.ones_like(high) if reg=='all' else d>0 if reg=='up' else d<0
 mask=high&direction;rest=good&~high&direction
 return mask,rest
def score(x,m,p,s,d,q,reg):
 mask,rest=masks(s,d,q,reg);v,n,a=measure(x,m,p,mask,rest)
 return v,n,a
def controls(x,m):
 n,a,b,vx,vm,cv=mom(x,m,np.isfinite(x)&np.isfinite(m))
 return np.array([-cv/np.sqrt(vx*vm),-cv/vm,-cv,-np.sqrt(vx),a])
def rho(a,b):
 mask=np.isfinite(a)&np.isfinite(b)
 if mask.sum()<10:return np.nan
 x=rankdata(a[mask]);y=rankdata(b[mask]);x-=x.mean();y-=y.mean();d=np.linalg.norm(x)*np.linalg.norm(y)
 return np.dot(x,y)/d if d>0 else np.nan
def batch_ev(S,target,own,F):
 # vectorized rank calculations; choose top names from historical scores BEFORE outcomes
 good=np.isfinite(S);n=good.sum(axis=1);k=S.shape[0]
 vals=[]
 def corr(A,B):
  B=np.broadcast_to(B,A.shape);mask=np.isfinite(A)&np.isfinite(B)
  ra=rankdata(np.where(mask,A,np.nan),axis=1,nan_policy='omit');rb=rankdata(np.where(mask,B,np.nan),axis=1,nan_policy='omit')
  ra=ra-np.nanmean(ra,axis=1)[:,None];rb=rb-np.nanmean(rb,axis=1)[:,None]
  d=np.sqrt(np.nansum(ra*ra,axis=1)*np.nansum(rb*rb,axis=1));return np.where(mask.sum(axis=1)>=10,np.nansum(ra*rb,axis=1)/d,np.nan)
 cs=[corr(S,target[j]) for j in [0,1,5,9]]+[corr(S,own),corr(S,F)]
 for i in range(k):
  if n[i]<10:vals.append(None);continue
  top=np.flatnonzero(good[i]);top=top[np.argsort(-S[i,top],kind='stable')[:int(np.ceil(n[i]*.1))]]
  vals.append((int(n[i]),int(np.isfinite(target[0][good[i]]).sum()),*[v[i] for v in cs],np.nanmean(-target[0][top]),np.nanmean(target[5][top]),np.nanmean(target[8][top]),int(np.isfinite(target[0][top]).sum()),len(top)))
 return vals
def ev(s,target,own,pc):return batch_ev(s[None,:],target,own,pc[None,:])[0]
def getblock(Y,M,states,pcs,a,b,ids,align):
 x=Y[a:b,ids];m=M[a:b,ids];out={}
 for k in K:
  j=a-1 if align=='lagged' else a;t=b-1 if align=='lagged' else b
  z=states[k][:,j:t,ids];p=pcs[k][0 if align=='lagged' else 1][a:b,ids]
  out[k]=(z,p)
 return x,m,out
def curve(x,m,p,s):
 order=np.argsort(np.where(np.isfinite(s),s,-np.inf),axis=0,kind='stable');rank=np.empty_like(order);np.put_along_axis(rank,order,np.arange(len(s))[:,None],axis=0)
 nn=np.isfinite(s).sum(axis=0);pct=(rank-(len(s)-nn)+.5)/np.maximum(nn,1)
 out=[]
 for qi in range(5):
  mask=np.isfinite(s)&(pct>=qi/5)&(pct<(qi+1)/5);zz,_,_=measure(x,m,p,mask,~mask);out.append(-zz[0])
 return np.array(out)
def target_from(v,mean,x,m):
 # Append absolute conditional return and ordinary whole-period volatility and growth.
 # Common conditional negative corr/cov/risk, and growth.
 grow=np.expm1(np.log1p(x).sum(axis=0)*52/len(x))
 return np.vstack([v,mean,grow])
def previous(R,bench,origin,ids):
 # previous locked absolute adverse returns: cap daily 3y worst10 and EW weekly 10y worst10
 ans=[]
 for ref,l,f in [('cap',3,'D'),('equal',10,'W')]:
  start=pd.Timestamp(origin-l,1,1);end=pd.Timestamp(origin,1,1);z=R.loc[(R.index>=start)&(R.index<end)].iloc[:,ids];b=bench.loc[z.index,ref]
  if f=='W':
   g=pd.MultiIndex.from_arrays([z.index.year,z.index.to_period('W-FRI')]);z=(1+z).groupby(g).prod(min_count=1)-1;b=(1+b).groupby(g).prod(min_count=1)-1
  x=z.to_numpy();m=b.to_numpy();good=np.flatnonzero(np.isfinite(m));k=max(1,int(.1*len(good)));i=good[np.argsort(m[good],kind='stable')[:k]];i=i[m[i]<0]
  ans.append(np.mean(x[i],axis=0) if len(i)>=8 and len(good)>=.95*len(m) else np.full(len(ids),np.nan))
 return np.array(ans)
def run(u,lo,hi):
 R,M,X,idx,names,starts,ends,roster,Y=load(u);dates=idx[ends];bench=pd.read_parquet(P/'benchmark_returns.parquet')
 ref=np.array([ew_ref(w,roster[max(0,a-1)]) for a,w in zip(starts,Y)])
 states={};pcs={};bases={}
 for k in K:
  f=np.load(f'{u}_{k}_state.npz');assert np.array_equal(f['names'],names.to_numpy(str))
  states[k]=f['state'];pcs[k]=(f['pc_next'],f['pc_current']);bases[k]=f['base']
 rows=[];curves=[];coverage=[];latest=[];diags=[];episodes=[]
 for y in range(lo,hi+1):
  a=dates.searchsorted(pd.Timestamp(y,1,1));p=idxat(idx,y-10);d=idxat(idx,y)
  if d-p<2400 or a<2:continue
  hist=X[p:d];ok=np.isfinite(hist).all(axis=0)&(np.std(hist,axis=0)>0)&~names.isin(DIAG)
  if u=='SP500':ok&=roster[d]
  ids=np.flatnonzero(ok);n=len(ids)
  if n<10:continue
  dd=np.flatnonzero(np.isfinite(hist).all(axis=0)&names.isin(DIAG)&(np.std(hist,axis=0)>0)) if u!='SP500' else np.array([],int)
  ids=np.r_[ids,dd];ns=names[ids];futures={}
  for h in H:
   if y+h>2026:continue
   b=dates.searchsorted(pd.Timestamp(y+h,1,1));complete=np.isfinite(Y[a:b,ids]).all(axis=0)
   coverage.append((u,y,h,n,int(complete[:n].sum())))
   for align in ['lagged','current']:
    xx,mm,ss=getblock(Y,ref,states,pcs,a,b,ids,align)
    # Complete future outcomes only; do not use for signal construction.
    xx[:,~complete]=np.nan
    commons={};own={};fcv={}
    for reg in REG:
     z,pc=ss[21];v,nn,mu=score(xx,mm,pc,z[0],z[3],.2,reg);commons[reg]=target_from(v,mu,xx,mm)
    for k in K:
     z,pc=ss[k]
     for measure_id in range(3):
      fcv[(k,measure_id)]=curve(xx,mm,pc,z[measure_id])
      for q in (Q if align=='lagged' else [.2]):
       for reg in REG:
        v,nn,mu=score(xx,mm,pc,z[measure_id],z[3],q,reg);own[(k,measure_id,q,reg)]=(v,nn)
    futures[(align,h)]=(commons,own,complete,fcv)
  prev=previous(R,bench,y,ids)
  for l in L:
   st=dates.searchsorted(pd.Timestamp(y-l,1,1))
   if st<1:continue
   # ordinary control once per lookback; previous methods separately fixed l=3/10
   xx=Y[st:a,ids];mm=ref[st:a,ids];ctl=controls(xx,mm)
   for align in ['lagged','current']:
    x,m,ss=getblock(Y,ref,states,pcs,st,a,ids,align)
    for h in H:
     if (align,h) not in futures:continue
     commons,own,complete,fcv=futures[(align,h)]
     for reg in REG:
      target=commons[reg][:,:n]
      for metric,r in zip(['ordinary_neg_corr','ordinary_neg_beta','ordinary_neg_cov','ordinary_neg_vol','ordinary_mean'],batch_ev(ctl[:,:n],target,target[0],np.full((5,n),np.nan))):
       if r:rows.append((u,y,l,h,align,0,'ordinary',1.,reg,metric,0,*r))
      for j,metric in enumerate(['previous_cap_abs','previous_equal_abs']):
       if l!=[3,10][j]:continue
       r=ev(prev[j,:n],target,target[0],np.full(n,np.nan))
       if r:rows.append((u,y,l,h,align,0,'previous',.1,reg,metric,0,*r))
    for k in K:
     z,pc=ss[k]
     for mid,measure_id in enumerate(['pairwise','pca','agreement']):
      s=z[mid];direction=z[3]
      cv=curve(x,m,pc,s)
      for h in H:
       if (align,h) not in futures:continue
       fcv=futures[(align,h)][3][(k,mid)][:,:n];aa=cv[:,:n]
       diff=aa[-1]-aa[0];fdiff=fcv[-1]-fcv[0]
       valid=np.isfinite(aa).all(axis=0)&np.isfinite(fcv).all(axis=0)
       rmse=np.sqrt(np.mean((aa[:,valid]-fcv[:,valid])**2,axis=0)) if valid.any() else np.array([np.nan])
       null=np.sqrt(np.mean((aa[:,valid]-np.roll(fcv[:,valid],1,axis=1))**2,axis=0)) if valid.any() else np.array([np.nan])
       curves.append((u,y,l,h,align,k,measure_id,*np.nanmean(aa,axis=1),*np.nanmean(fcv,axis=1),rho(diff,fdiff),int(valid.sum()),np.nanmean(rmse),np.nanmean(null)))
      for q in (Q if align=='lagged' else [.2]):
       for reg in REG:
        v,nt,mu=score(x,m,pc,s,direction,q,reg)
        if y==2026:
         for j,ticker in enumerate(ns):
          latest.append((u,y,l,align,k,measure_id,q,reg,ticker,j>=n,int(nt[j]),mu[j],*v[:,j]))
        for h in H:
         if (align,h) not in futures:continue
         commons,own,complete,fcv=futures[(align,h)];target=commons[reg][:,:n];fv,fn=own[(k,mid,q,reg)]
         # same target separate from exact same-score future persistence
         for metric,r in zip(MET,batch_ev(v[:,:n],target,fv[0,:n],fv[:,:n])):
          if r:rows.append((u,y,l,h,align,k,measure_id,q,reg,metric,float(np.nanmedian(nt[:n])),*r))
         if len(dd) and l in [5,10] and q==.2:
          for j in range(n,len(ns)):diags.append((u,y,l,h,align,k,measure_id,reg,ns[j],int(nt[j]),mu[j],*v[:,j],*fv[:,j]))
  if y%5==0 or y==2026:print(u,y,len(rows),flush=True)
 base=f'{u}_{lo}_{hi}'
 cols=['universe','origin','lookback','horizon','alignment','window','sync_measure','q','regime','metric','median_train_weeks','n_scored','n_future','common_corr_ic','common_beta_ic','common_risk_ic','growth_ic','own_corr_ic','persistence','top_future_corr','top_future_risk','top_future_return','top_observed','top_selected']
 pd.DataFrame(rows,columns=cols).to_parquet(base+'_results.parquet',index=False,compression='zstd')
 pd.DataFrame(curves,columns=['universe','origin','lookback','horizon','alignment','window','sync_measure','q1','q2','q3','q4','q5','f_q1','f_q2','f_q3','f_q4','f_q5','curve_slope_ic','n_curve','curve_rmse','curve_null_rmse']).to_csv(base+'_curves.csv',index=False)
 pd.DataFrame(coverage,columns=['universe','origin','horizon','eligible','complete']).to_csv(base+'_coverage.csv',index=False)
 pd.DataFrame(latest,columns=['universe','origin','lookback','alignment','window','sync_measure','q','regime','ticker','diagnostic','weeks','conditional_return',*MET]).to_parquet(base+'_latest.parquet',index=False,compression='zstd')
 pd.DataFrame(diags,columns=['universe','origin','lookback','horizon','alignment','window','sync_measure','regime','ticker','weeks','conditional_return',*MET,*['future_'+s for s in MET]]).to_parquet(base+'_diagnostic.parquet',index=False,compression='zstd')
 print('DONE',base,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

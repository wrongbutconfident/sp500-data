from run import *
rng=np.random.default_rng(771)
# Exact PCA removal audit, compare all 12 cases to direct recomputation.
raw=rng.normal(size=(21,12));sd=raw.std(axis=0,ddof=1);z=(raw-raw.mean(axis=0))/sd/np.sqrt(len(raw)-1)
base,loo,full,w,fall,err=pca_loo(z,sd)
truth=np.array([np.linalg.eigvalsh(np.delete(z,j,axis=1)@np.delete(z,j,axis=1).T)[-1]/11 for j in range(12)])
assert np.max(abs(truth-loo))<1e-8 and np.max(abs(np.diag(w)))==0
# 800 nonoverlapping weeks, exact leave-one-out direction agreement, contemporaneous and next-week.
rows=[]
for case in ['independent','stable_factor','regime_dependent']:
 n=24;weeks=800;T=weeks*5
 state=np.repeat((np.arange(weeks)//12)%2,5);factor=rng.normal(size=T)*np.where(state,.025,.003)
 noise=rng.normal(0,.01,(T,n))
 if case=='independent':r=noise
 else:
  beta=np.ones((T,n));beta[:,0:4]=.2
  if case=='regime_dependent':beta[:,4:8]=np.where(state[:,None]>0,-.4,.8)
  r=noise+factor[:,None]*beta
 wret=r.reshape(weeks,5,n).sum(axis=1);ref=(wret.sum(axis=1,keepdims=True)-wret)/(n-1)
 S=np.zeros((3,weeks,n));P=np.zeros((weeks,n));D=np.zeros((weeks,n));cont=np.zeros((weeks,n))
 for j in range(weeks):
  raw=r[j*5:j*5+5];bs,vs,full,weights,*_=compute_window(raw,raw.std(axis=0,ddof=1))
  S[:,j]=np.array(vs[:3]);D[j]=vs[3];cont[j]=bs[2];P[j]=wret[j]@weights
 for align in ['current','lagged']:
  off=0 if align=='current' else 1
  x=wret[off:];m=ref[off:];pc=P[off:];ss=S[:,:weeks-off];ds=D[:weeks-off]
  for mid,method in enumerate(['pairwise','pca','agreement']):
   v,nt,mu=score(x,m,pc,ss[mid],ds,.2,'all')
   inc,_,_=score(x,m,pc,cont[:weeks-off],ds,.2,'all') if method=='agreement' else (np.full_like(v,np.nan),None,None)
   for name,idx in [('weak_beta',slice(0,4)),('regime_resistant',slice(4,8)),('ordinary',slice(8,None))]:
    rows.append((case,align,method,name,np.nanmean(-v[0,idx]),np.nanmean(-v[1,idx]),np.nanmean(v[5,idx]),np.nanmean(-inc[0,idx]),np.nanmean(nt[idx])))
pd.DataFrame(rows,columns=['control','alignment','sync_measure','group','conditional_corr','conditional_beta','risk_reduction','self_including_agreement_corr','mean_weeks']).to_csv('synthetic.csv',index=False)
print('PCA exact audit max error',np.max(abs(truth-loo)))
print(pd.DataFrame(rows,columns=['control','alignment','sync_measure','group','conditional_corr','conditional_beta','risk_reduction','self_including_agreement_corr','mean_weeks']).query("alignment=='current' and sync_measure=='agreement'").to_string(index=False))

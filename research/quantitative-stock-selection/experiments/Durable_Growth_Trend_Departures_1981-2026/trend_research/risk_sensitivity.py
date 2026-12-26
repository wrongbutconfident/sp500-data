from departure import *
def main():
 pan=panel();D,dates,names,n,p,A,prior,r,ref,models=pan
 e,de,iv,me,br,ss,rr,b=models['rolling5'];rows=[];diagnostics=[]
 notdiag=~np.isin([t.removeprefix('W:') for t in names],list(DIAG));base=prior[:,:n]&notdiag[:n];mp={t:j for j,t in enumerate(names[:n])};remove=np.array([mp.get(t.removeprefix('W:'),-1) for t in names])
 sync=np.full_like(r,np.nan)
 for t in range(12,len(dates)):sync[t]=sync_loo(r[t-11:t+1,:n],base[t],remove)
 for y in range(1981,2027):
  t=dates.searchsorted(f'{y}-01-01');ok=prior[t]&notdiag
  for w in W:
   if t<12*w:continue
   past=slice(t-w*12,t);x=r[past];m=ref[past];valid=np.isfinite(x).all(0);bet,co=moments(x,m,np.ones(x.shape,bool));baseline=-bet
   cut=np.nanquantile(sync[past],.8,axis=0);mask=(sync[past]>=cut)&(m<0)
   bb,cc=moments(x,m,mask);scores={'raw_return_sync_neg_corr':-cc,'raw_return_sync_neg_beta':-bb,'ordinary_neg_beta':baseline}
   sc,_=measures(x,rr['broad_fixed'][past],e[past],de[past],iv[past],me[past])
   scores.update({f'rolling5|broad_fixed|{k}':v for k,v in sc.items()})
   if y==2026 and w==5:
    for j in np.flatnonzero(~notdiag):
     diagnostics.append((names[j],int(np.isfinite(x[:,j]).sum()),int(rr['broad_fixed'][past,j].sum()),*[scores[k][j] for k in scores]))
   for h in H:
    if y+h>2026:continue
    end=dates.searchsorted(f'{y+h}-01-01');f=slice(t,end);endok=np.isfinite(p[end-1]);target={}
    for k,z in [('abs',r),('innovation',iv),('level',e),('positive',np.where(np.isfinite(r),r>0,np.nan))]:target[k],_=mean_mask(z[f],rr['broad_fixed'][f],2)
    for u,uu in [('SP',np.arange(len(names))<n),('World',np.arange(len(names))>=n)]:
     for tar,z in target.items():
      for k,v in scores.items():
       sel=ok&uu&valid&np.isfinite(z)&np.isfinite(v)&np.isfinite(baseline)
       for sensitivity,qq in [('available',sel),('endpoint',sel&endok)]:
        a,c=ic(v[qq],z[qq]);b,_=ic(baseline[qq],z[qq]);rows.append((u,y,w,h,k,tar,sensitivity,c,a,b))
 pd.DataFrame(diagnostics,columns=['ticker','months_observed','adverse_months',*scores]).to_csv(O/'heldout_2026_scores.csv',index=False)
 pd.DataFrame(rows,columns=['universe','origin','lookback','horizon','method','target','sensitivity','n','ic','matched_beta_ic']).to_csv(O/'response_endpoint_sensitivity.csv',index=False)
if __name__=='__main__':main()

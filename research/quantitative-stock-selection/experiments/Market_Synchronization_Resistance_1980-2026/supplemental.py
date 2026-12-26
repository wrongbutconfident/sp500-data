from run import *
# Prior-threshold validation (fixed threshold, compared to realized quantile) and disjoint episode study.
def run2(u):
 R,M,X,idx,names,starts,ends,roster,Y=load(u);dates=idx[ends]
 ref=np.array([ew_ref(w,roster[max(0,a-1)]) for a,w in zip(starts,Y)])
 arr=np.load(f'{u}_21_state.npz');s=arr['state'][0];d=arr['state'][3];base=arr['base'][0];pc0=arr['pc_next'];pc1=arr['pc_current'];out=[];eps=[];profile=[]
 for y in range(2011,2026):
  a=dates.searchsorted(pd.Timestamp(y,1,1));st=dates.searchsorted(pd.Timestamp(y-5,1,1));p=idxat(idx,y-10);dt=idxat(idx,y)
  ids=np.flatnonzero(np.isfinite(X[p:dt]).all(axis=0)&(np.std(X[p:dt],axis=0)>0)&~names.isin(DIAG)&(roster[dt] if u=='SP500' else True))
  if len(ids)<10:continue
  for align in ['lagged','current']:
   off=1 if align=='lagged' else 0;pc=pc0 if off else pc1
   hs=s[st-off:a-off,ids];hd=d[st-off:a-off,ids];x=Y[st:a,ids];m=ref[st:a,ids]
   threshold=np.nanquantile(hs,.8,axis=0);v,nt,mu=score(x,m,pc[st:a,ids],hs,hd,.2,'all');ordinary=controls(x,m)
   for h in H:
    if y+h>2026:continue
    b=dates.searchsorted(pd.Timestamp(y+h,1,1));xx=Y[a:b,ids];mm=ref[a:b,ids];xx[:,~np.isfinite(xx).all(axis=0)]=np.nan
    fs=s[a-off:b-off,ids];fd=d[a-off:b-off,ids]
    mask=fs>=threshold;vv,nn,mu=measure(xx,mm,pc[a:b,ids],mask,~mask&np.isfinite(fs))
    for label,pred in [('conditional_neg_corr',v[0]),('ordinary_neg_corr',ordinary[0]),('conditional_neg_cov',v[2]),('ordinary_neg_cov',ordinary[2]),('delta_corr',v[6])]:
     out.append((u,y,h,align,label,len(ids),np.median(nt),np.median(nn),rho(pred,vv[0]),rho(pred,vv[5]),rho(pred,vv[6])))
 # causal episodes: >trailing five-year 80th percentile of market-wide state, threshold uses prior weeks.
 threshold=pd.Series(base,index=dates).rolling(260,min_periods=200).quantile(.8).shift(1).to_numpy()
 hot=np.flatnonzero((base>=threshold)&(dates>=pd.Timestamp('1980-01-01'))&(dates<pd.Timestamp('2026-01-01')))
 clusters=[]
 for j in hot:
  if not clusters or j-clusters[-1][-1]>4:clusters.append([j])
  else:clusters[-1].append(j)
 for eid,g in enumerate(clusters):
  if len(g)<2:continue
  a,b=g[0],g[-1]+1;y=dates[a].year;origin=dates.searchsorted(pd.Timestamp(y,1,1))
  if y<1980 or origin<261:continue
  p=idxat(idx,y-10);dt=idxat(idx,y);ids=np.flatnonzero(np.isfinite(X[p:dt]).all(axis=0)&(np.std(X[p:dt],axis=0)>0)&~names.isin(DIAG)&(roster[dt] if u=='SP500' else True))
  if len(ids)<10:continue
  q=dates.searchsorted(pd.Timestamp(y-5,1,1));xx=Y[q:origin,ids];mm=ref[q:origin,ids]
  v,nt,mu=score(xx,mm,pc0[q:origin,ids],s[q-1:origin-1,ids],d[q-1:origin-1,ids],.2,'all');ctl=controls(xx,mm)
  # both predictors calibrated only before Jan origin, which is <= episode start
  er=Y[a:b,ids];em=ref[a:b,ids];complete=np.isfinite(er).all(axis=0)&np.isfinite(em).all(axis=0)
  r=np.prod(1+er,axis=0)-1;market=np.prod(1+em,axis=0)-1
  n,ar,mr,vx,vm,cv=mom(er,em,np.isfinite(er)&np.isfinite(em));risk=(1-.99**2)*vm-.01**2*vx-2*.99*.01*cv
  for label,pred in [('conditional_neg_corr',v[0]),('ordinary_neg_corr',ctl[0]),('conditional_neg_cov',v[2]),('ordinary_neg_cov',ctl[2]),('delta_corr',v[6])]:
   scored=np.flatnonzero(np.isfinite(pred));sel=scored[np.argsort(-pred[scored],kind='stable')[:int(np.ceil(len(scored)*.1))]];obs=sel[complete[sel]]
   eps.append((u,eid,dates[a],dates[b-1],y,len(g),b-a,float(np.mean(base[g])),np.sign(np.nanmean(market)),label,len(sel),len(obs),np.nanmean(r[obs]),np.nanmean(market[obs]),np.nanmean(risk[obs]),np.nanmean(r[complete]),np.nanmean(risk[complete])))
 # Jan 2026 shorter diagnostics, point-in-time candidate state excludes held-out names.
 if u=='World84':
  y=2026;a=dates.searchsorted(pd.Timestamp(y,1,1));end=idxat(idx,y)
  for l in L:
   q=dates.searchsorted(pd.Timestamp(y-l,1,1));start=idxat(idx,y-l);valid=np.isfinite(X[start:end]).all(axis=0)&names.isin(DIAG);ids=np.flatnonzero(valid)
   if not len(ids):continue
   for k in K:
    f=np.load(f'{u}_{k}_state.npz');z=f['state'];pnext=f['pc_next'];pcurrent=f['pc_current']
    for align in ['lagged','current']:
     off=1 if align=='lagged' else 0;pc=pnext if off else pcurrent
     for mid,measure_id in enumerate(['pairwise','pca','agreement']):
      for reg in REG:
       v,nt,mu=score(Y[q:a,ids],ref[q:a,ids],pc[q:a,ids],z[mid,q-off:a-off][:,ids],z[3,q-off:a-off][:,ids],.2,reg)
       for j,i in enumerate(ids):profile.append((l,k,align,measure_id,reg,names[i],int(nt[j]),mu[j],*v[:,j]))
 pd.DataFrame(out,columns=['universe','origin','horizon','alignment','metric','eligible','median_train_weeks','median_forward_weeks','corr_ic','risk_ic','delta_corr_ic']).to_csv(u+'_fixed_threshold.csv',index=False)
 pd.DataFrame(eps,columns=['universe','episode','start','end','origin','hot_weeks','span_weeks','mean_sync','direction','metric','selected','observed','top_return','top_market','top_risk_reduction','all_return','all_risk_reduction']).to_csv(u+'_episodes.csv',index=False)
 if profile:pd.DataFrame(profile,columns=['lookback','window','alignment','sync_measure','regime','ticker','weeks','conditional_return',*MET]).to_csv('diagnostic_short_Jan2026.csv',index=False)
 print(u,'supplemental',len(out),len(eps),flush=True)
if __name__=='__main__':run2(sys.argv[1])

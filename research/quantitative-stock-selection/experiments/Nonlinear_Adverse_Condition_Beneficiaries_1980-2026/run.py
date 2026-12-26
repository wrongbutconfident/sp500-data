import numpy as np,pandas as pd,hashlib,json,warnings,sys
from scipy.stats import rankdata
from pathlib import Path
warnings.filterwarnings('ignore',category=RuntimeWarning)
P=Path('inputs')
for f,h in json.loads((P/'manifest.json').read_text())['frozen_inputs'].items():
 assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h,f
B=pd.read_parquet(P/'benchmark_returns.parquet')
M=pd.read_parquet(P/'membership.parquet')
U={'SP500':pd.read_parquet(P/'sp500_returns.parquet'),'World84':pd.read_parquet(P/'world_returns.parquet')}
D=set(['CALM','RGLD','FNV','WPM','OR'])
F=['D','W','M','Q','Y']; Q=[.05,.1,.2,.5]; L=[2,3,5,10]; H=[1,3,5]
METHOD=['abs','neg_beta','neg_corr','neg_cov','resid_full','resid_nonadverse','asym_beta','piecewise','positive_freq','quadratic','ordinary_neg_beta','ordinary_neg_corr','ordinary_neg_vol','ordinary_mean']
def member(dt):return set(M.loc[(M.start<=dt)&(M.end.isna()|(M.end>dt)),'ticker'])
def agg(x,index,f):
 if f=='D':return x
 if f=='W':g=index.year*100000+index.to_period('W-FRI').asi8
 else:g=index.to_period(f).asi8
 starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
 return np.expm1(np.add.reduceat(np.log1p(x),starts,axis=0))
def firstidx(idx,y):return idx.searchsorted(pd.Timestamp(y,1,1))
def loo(x,peer,minimum=.8):
 # peer boolean static or daily. Exclude tested stock even if its return is absent.
 good=np.isfinite(x)&peer; z=np.where(good,x,0); n=good.sum(axis=1,keepdims=True)-good
 denom=np.sum(np.broadcast_to(peer,x.shape),axis=1,keepdims=True)-peer
 return np.where((n>=np.ceil(minimum*denom))&(n>0),(z.sum(axis=1,keepdims=True)-z)/n,np.nan)
def constructed(R,uname):
 # Point-in-time roster; 5y strict daily eligibility; annual selections for reference.
 # first trading day close execution: new roster applies next daily return.
 x=R.to_numpy(dtype=np.float64); idx=R.index; names=R.columns; weights=np.zeros(x.shape,dtype=bool)
 old=[]; logs=[]
 for y in range(1975,2027):
  a=firstidx(idx,y); b=firstidx(idx,y+1); p=firstidx(idx,y-5); v=firstidx(idx,y-2)
  z=x[p:a]; ok=np.isfinite(z).all(axis=0)&(np.std(z,axis=0)>0)&~names.isin(D)
  if uname=='SP500':ok&=names.isin(member(idx[a]))
  cand=np.flatnonzero(ok); chosen=[]
  if len(cand):
   cor=np.corrcoef(z[:,cand],rowvar=False); cor=np.atleast_2d(cor)
   order=np.argsort(np.std(x[v:a,cand],axis=0,ddof=1),kind='stable')
   chosen_local=[]
   for i in order:
    if all(cor[i,j]<=.5 for j in chosen_local):chosen_local.append(i)
    if len(chosen_local)==50:break
   chosen=cand[chosen_local].tolist()
  weights[a,old]=True;weights[a+1:b,chosen]=True;old=chosen
  logs.extend((uname,y,names[i],len(chosen)) for i in chosen)
 pd.DataFrame(logs,columns=['universe','year','ticker','holdings']).to_csv(f'constructed_{uname}.csv',index=False)
 return loo(x,weights,.8)
def moments(x,m,mask):
 n=mask.sum(axis=0);sx=np.where(mask,x,0).sum(axis=0)/n;sm=np.where(mask,m,0).sum(axis=0)/n
 a=np.where(mask,x-sx,0);b=np.where(mask,m-sm,0)
 vx=(a*a).sum(axis=0)/n;vm=(b*b).sum(axis=0)/n;cv=(a*b).sum(axis=0)/n
 return n,sx,sm,vx,vm,cv
def slope(o):return o[5]/o[4]
def score(x,m,qs=Q):
 # All periods must be complete for a score, including benchmark. Use same eligibility across lookbacks.
 m=np.broadcast_to(m,x.shape); good=np.isfinite(x)&np.isfinite(m); full=good.all(axis=0)
 o=moments(x,m,good);n,sx,sm,vx,vm,cv=o; beta=slope(o)
 # quadratic coefficient represents return per 1 SD squared market move, residualize square on linear market.
 z=(m-sm)/np.sqrt(vm); zz=z*z; zzc=zz-np.nanmean(zz,axis=0); zres=zzc-z*np.nanmean(zzc*z,axis=0)
 quad=np.nanmean(zres*(x-sx),axis=0)/np.nanmean(zres*zres,axis=0)
 quad[(n<12)|~full]=np.nan
 base=np.array([-beta,-cv/np.sqrt(vm*vx),-np.sqrt(vx),sx]);base[:,~full|(n<5)]=np.nan
 # independently sorted benchmark per target, tie order chronological.
 order=np.argsort(m,axis=0,kind='stable'); ranks=np.empty_like(order);np.put_along_axis(ranks,order,np.arange(len(x))[:,None],axis=0)
 out={}
 for q in qs:
  tail=good&(ranks<max(1,int(len(x)*q)))&(m<0)
  rest=good&~tail
  a=moments(x,m,tail); b=moments(x,m,rest)
  nt,at,mt,vt,vmt,ct=a; nr,ar,mr,vr,vmr,cr=b; bt=slope(a);br=slope(b)
  # tail-boundary hinge, measured in market SD units. Below cutoff, positive coefficient adds return.
  cut=np.take_along_axis(m,order[min(len(x)-1,max(0,int(len(x)*q)-1)):min(len(x)-1,max(0,int(len(x)*q)-1))+1],axis=0)[0]
  hinge=np.maximum(np.minimum(cut,0)-m,0)/np.sqrt(vm)
  hc=hinge-np.nanmean(hinge,axis=0); hr=hc-z*np.nanmean(hc*z,axis=0)
  piece=np.nanmean(hr*(x-sx),axis=0)/np.nanmean(hr*hr,axis=0)
  s=np.array([at,-bt,-ct/np.sqrt(vmt*vt),-ct*nt/(nt-1),at-sx-beta*(mt-sm),at-ar-br*(mt-mr),br-bt,piece,np.sum(tail&(x>0),axis=0)/nt])
  s[:,~full|(nt<5)]=np.nan
  s[5:8, nr<5]=np.nan
  s[7,n<12]=np.nan
  out[q]=(s,nt)
 out[1.]=(np.vstack([quad,base]),n)
 return out
def target(x,m,priorx,priorm):
 m=np.broadcast_to(m,x.shape); priorm=np.broadcast_to(priorm,priorx.shape)
 good=np.isfinite(x)&np.isfinite(m); complete=good.all(axis=0)
 order=np.argsort(m,axis=0,kind='stable');ranks=np.empty_like(order);np.put_along_axis(ranks,order,np.arange(len(x))[:,None],axis=0)
 tail=good&(ranks<max(1,int(len(x)*.2)))&(m<0)
 n,a,mt,*_=moments(x,m,tail);o=moments(priorx,priorm,np.isfinite(priorx)&np.isfinite(priorm))
 residual=a-o[1]-slope(o)*(mt-o[2])
 a[~complete|(n<2)]=np.nan; residual[~complete|(n<2)|~np.isfinite(priorm).all(axis=0)]=np.nan
 return a,residual,n
def rho(a,b):
 mask=np.isfinite(a)&np.isfinite(b); n=mask.sum()
 if n<10:return np.nan
 ra=rankdata(a[mask]);rb=rankdata(b[mask]);ra-=ra.mean();rb-=rb.mean()
 return np.dot(ra,rb)/np.sqrt(np.dot(ra,ra)*np.dot(rb,rb)) if np.any(ra) and np.any(rb) else np.nan
def ev(s,targets,persist,names):
 # Selection before forward coverage; no replacing missing names with future survivors.
 valid=np.isfinite(s); inds=np.flatnonzero(valid); n=len(inds)
 if n<10:return None
 k=int(np.ceil(n*.1)); top=inds[np.argsort(-s[inds],kind='stable')[:k]]
 out=[n, int(np.isfinite(targets[0][inds]).sum()),rho(s,persist),k]
 for a in targets:
  isgood=np.isfinite(a[top]); out.extend([rho(s,a),np.nanmean(a[top]) if isgood.any() else np.nan,np.nanmean(a[inds]) if np.isfinite(a[inds]).any() else np.nan,int(isgood.sum())])
 out.append(np.nanmean(targets[0][top]>0) if np.isfinite(targets[0][top]).all() else np.mean(targets[0][top][np.isfinite(targets[0][top])]>0) if np.isfinite(targets[0][top]).any() else np.nan)
 return out
targets_names=['equal_abs','equal_residual','own_abs','own_residual','growth','neg_vol','downside_reduction']
cols=['universe','reference','origin','horizon','lookback','frequency','q','metric','train_tail_median','train_tail_min','eligible','n_scored','n_future','persistence','top_n']+[z+'_'+k for z in targets_names for k in ['ic','top','all','top_observed']]+['positive_hit']
for uname,R in U.items():
 R=R.sort_index(axis=1);idx=R.index;X=R.to_numpy(dtype=np.float64);names=R.columns
 if len(sys.argv)>2 and uname!=sys.argv[2]:continue
 refs=[sys.argv[1]] if len(sys.argv)>1 else ['cap','equal','loo','constructed']
 C=constructed(R,uname) if 'constructed' in refs else None
 for ref in refs:
  rows=[]; latest=[];diagnostics=[];coverage=[];sample=[]
  for y in range(1980,2027):
   a=firstidx(idx,y);p=firstidx(idx,y-10); end=firstidx(idx,min(2026,y+5))
   prior=X[p:a];ok=np.isfinite(prior).all(axis=0)&(np.std(prior,axis=0)>0)&~names.isin(D)
   if uname=='SP500':ok&=names.isin(member(idx[a]))
   ids=np.flatnonzero(ok); n=len(ids)
   if n<10 or a-p<2400:continue
   di=np.flatnonzero(names.isin(D)&np.isfinite(prior).all(axis=0)&(np.std(prior,axis=0)>0)) if uname!='SP500' else np.array([],dtype=int)
   ids=np.r_[ids,di]; ns=names[ids].tolist(); xx=X[p:end,ids]; dates=idx[p:end]
   eq=B.equal.iloc[p:end].to_numpy()[:,None]
   if ref=='loo':
    peer=np.arange(len(ids))[None,:]<n; mm=loo(xx,peer)
   elif ref=='constructed':mm=C[p:end,ids]
   else:mm=B[ref].iloc[p:end].to_numpy()[:,None]
   if ref in ['cap','equal'] and not np.isfinite(mm[:a-p]).all():continue
   if not np.isfinite(mm[:a-p]).any(axis=0).all():continue
   histbars={}; future={}; monthlyprior=(agg(xx[:a-p],dates[:a-p],'M'),agg(mm[:a-p],dates[:a-p],'M'),agg(eq[:a-p],dates[:a-p],'M'))
   for h in H:
    if y+h>2026:continue
    e=firstidx(idx,y+h)-p; xd=xx[a-p:e]; md=mm[a-p:e]; ed=eq[a-p:e]; dt=dates[a-p:e]
    xb=agg(xd,dt,'M'); mb=agg(md,dt,'M'); eb=agg(ed,dt,'M')
    ea,er,et=target(xb,eb,monthlyprior[0],monthlyprior[2]);oa,orr,ot=target(xb,mb,monthlyprior[0],monthlyprior[1])
    growth=np.expm1(np.log1p(xd).sum(axis=0)/h);nv=-np.std(xd,axis=0,ddof=1)*np.sqrt(252)
    # Positive = reduction of daily downside semivariance from replacing 1% of reference with stock.
    risk=np.mean(np.minimum(md,0)**2-np.minimum(.99*md+.01*xd,0)**2,axis=0)
    tg=[ea,er,oa,orr,growth,nv,risk]
    fs={f:score(agg(xd,dt,f),agg(md,dt,f)) for f in F}
    future[h]=(tg,fs)
    coverage.append((uname,ref,y,h,n,np.isfinite(ea[:n]).sum(),np.isfinite(oa[:n]).sum(),np.isfinite(risk[:n]).sum(),np.nanmedian(et),np.nanmedian(ot)))
   for l in L:
    t0=firstidx(idx,y-l)-p; dt=dates[t0:a-p]
    for f in F:
     sc=score(agg(xx[t0:a-p],dt,f),agg(mm[t0:a-p],dt,f))
     for q,(ss,tail) in sc.items():
      if q==1.: meth=METHOD[9:]
      else:meth=METHOD[:9]
      for i,metric in enumerate(meth):
       s=ss[i]
       if y==2026:
        latest.extend((uname,ref,y,l,f,q,metric,ticker,float(s[j]),int(tail[j]),j>=n) for j,ticker in enumerate(ns))
       med=float(np.median(tail[:n])); mn=int(tail[:n].min())
       sample.append((y,l,f,q,metric,n,med,mn,int(np.isfinite(s[:n]).sum())))
       if np.isfinite(s[:n]).sum()<10:continue
       for h,(tg,fs) in future.items():
        persist=fs[f][q][0][i]
        result=ev(s[:n],[v[:n] for v in tg],persist[:n],ns[:n])
        if result is not None:rows.append((uname,ref,y,h,l,f,q,metric,med,mn,n,*result))
        for j in range(n,len(ids)):
         diagnostics.append((uname,ref,y,h,l,f,q,metric,ns[j],s[j],persist[j],*(v[j] for v in tg),int(tail[j])))
   if y%10==0 or y==2026: print(uname,ref,y,'rows',len(rows),flush=True)
  base=f'{uname}_{ref}'
  pd.DataFrame(rows,columns=cols).to_parquet(base+'_origins.parquet',index=False,compression='zstd')
  pd.DataFrame(latest,columns=['universe','reference','origin','lookback','frequency','q','metric','ticker','score','tail_n','diagnostic']).to_parquet(base+'_latest.parquet',index=False,compression='zstd')
  pd.DataFrame(diagnostics,columns=['universe','reference','origin','horizon','lookback','frequency','q','metric','ticker','score','forward_same',*targets_names,'tail_n']).to_parquet(base+'_diagnostics.parquet',index=False,compression='zstd')
  pd.DataFrame(coverage,columns=['universe','reference','origin','horizon','eligible','equal_target_complete','own_target_complete','downside_complete','equal_tail_median','own_tail_median']).to_csv(base+'_coverage.csv',index=False)
  pd.DataFrame(sample,columns=['origin','lookback','frequency','q','metric','eligible','median_tail','min_tail','scored']).to_csv(base+'_samples.csv.gz',index=False,compression='gzip')
  print('FINISHED',base,flush=True)

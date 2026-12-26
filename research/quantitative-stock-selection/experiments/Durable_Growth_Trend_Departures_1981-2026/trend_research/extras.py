from departure import *
def synthetic():
 rng=np.random.default_rng(7241);rows=[]
 for kind in ['independent','common','true_adverse','reversal']:
  for rep in range(20):
   T=600;n=100;f=rng.normal(0,.035,T);shock=rng.random(T)<.10;f[shock]-=.12
   r=rng.normal(.007,.035,(T,n))
   if kind!='independent':r+=f[:,None]
   if kind in ['true_adverse','reversal']:
    r[shock,:10]-=2*f[shock,None]
    if kind=='reversal':r[300:,:10]+=2*f[300:,None]*shock[300:,None]
   p=np.cumsum(r,0);e=np.full_like(p,np.nan);iv=e.copy()
   for t in range(60,T):
    a,b=fit(p[t-60:t]);e[t]=p[t]-(a+b);iv[t]=r[t]-b
   med=np.stack([loo(x,np.ones(n,bool),np.arange(n))[0] for x in e]);br=np.stack([loo(x,np.ones(n,bool),np.arange(n))[1] for x in e]);reg=(med<-.10)&(br>=.65)
   inc=(np.nanmedian(e,1)<-.10)&(np.mean(e<0,1)>=.65)
   a,_=mean_mask(iv[:300],reg[:300],2);b,_=mean_mask(iv[300:],reg[300:],2);ai,_=mean_mask(iv[:300],inc[:300,None],2)
   corr,_=ic(a,b)
   rows.append((kind,rep,reg[60:].mean(),np.nanmean(a[:10])-np.nanmean(a[10:]),np.nanmean(b[:10])-np.nanmean(b[10:]),corr,np.nanmean(ai),np.nanmean(a)))
 pd.DataFrame(rows,columns=['kind','rep','regime_fraction','hedge_gap_dev','hedge_gap_val','ic','inclusive_innov','loo_innov']).to_csv(O/'synthetic.csv',index=False)
def episode_audit():
 x=pd.read_parquet(O/'episode_stock_results.parquet');x['universe']=np.where(x.ticker.str.startswith('W:'),'World','SP');x['ticker']=x.ticker.str.removeprefix('W:');x['absolute']=np.expm1(x.log_absolute);x['loss_bound']=x.absolute.where(x.endpoint_observed,-1.);x['positive']=(x.absolute>0).where(x.endpoint_observed);x['above_growth']=(x.log_growth_adjusted>0).where(x.endpoint_observed)
 x.groupby(['model','universe','ticker']).agg(episodes=('start','size'),observed=('endpoint_observed','sum'),membership_exit=('membership_exit','sum'),mean_abs=('absolute','mean'),loss_bound=('loss_bound','mean'),positive=('positive','mean'),above_growth=('above_growth','mean'),mean_adjusted_log=('log_growth_adjusted','mean'),above_trend_frequency=('positive_residual_frequency','mean'),first_above_month=('first_above_month',lambda a:a[a>=0].mean())).to_csv(O/'episode_company_summary.csv')
 x.groupby(['model','universe']).agg(n=('ticker','size'),endpoints=('endpoint_observed','sum'),exits=('membership_exit','sum'),absolute=('absolute','mean'),loss_bound=('loss_bound','mean')).to_csv(O/'episode_coverage.csv')
 z=pd.read_csv(O/'episode_company_summary.csv');z=z[(z.model=='rolling5')&(z.universe=='SP')&(z.observed>=8)&(z.observed/z.episodes>=.9)].copy();z['classification']=pd.NA
 z.loc[(z.mean_abs>0)&(z.positive>=.5),'classification']='positive-absolute descriptive'
 z.loc[(z.mean_abs>0)&(z.mean_adjusted_log>0)&(z.positive>=.5),'classification']='positive-absolute and trend-adjusted descriptive'
 z.sort_values('mean_adjusted_log',ascending=False).to_csv(O/'episode_screen_descriptive.csv',index=False)
 # consecutive independent episodes, equal company rank persistence
 rows=[]
 for (model,u),g in x[x.development_allowed].groupby(['model','universe']):
  dates=sorted(g.start.unique())
  for a,b in zip(dates[:-1],dates[1:]):
   m=g[g.start==a].merge(g[g.start==b],on='ticker');v,n=ic(m.log_growth_adjusted_x.to_numpy(),m.log_growth_adjusted_y.to_numpy());rows.append((model,u,a,b,n,v))
 pd.DataFrame(rows,columns=['model','universe','previous','next','n','ic']).to_csv(O/'episode_persistence.csv',index=False)
def prior_controls():
 D,dates,names,n,p,A,prior,r,ref,models=panel()
 D,sp,P,M=load('SP');_,world,Q,_=load('World');price=np.c_[P,Q];ret=np.vstack([np.full((1,len(names)),np.nan),np.diff(np.log(price),axis=0)])
 refcap=pd.read_parquet(I/'benchmark_returns.parquet').cap.reindex(D).to_numpy();refcap=np.log1p(refcap)
 # week-close return and LOO equal-weight mean of constituents at week start.
 ix=np.r_[np.flatnonzero(D.to_period('W')[:-1]!=D.to_period('W')[1:]),len(D)-1]
 wd=D[ix];wr=np.vstack([np.full((1,len(names)),np.nan),np.diff(np.log(price[ix]),axis=0)])
 base=np.vstack([np.zeros((1,n),bool),M[ix[:-1]]])&~np.isin(sp,list(DIAG))[None,:];mp={t:j for j,t in enumerate(sp)};remove=np.array([mp.get(t.removeprefix('W:'),-1) for t in names]);wm=np.stack([loo(v[:n],a,remove)[2] for v,a in zip(wr,base)])
 eps,delta,innov,med,br,sy,reg,b=models['rolling5'];rr=reg['broad_fixed'];notdiag=~np.isin([t.removeprefix('W:') for t in names],list(DIAG));rows=[]
 for y in range(1981,2026):
  t=dates.searchsorted(f'{y}-01-01');eligible=prior[t]&notdiag
  for k,w,x,m,dd in [('prior_equal_weekly_bottom10',10,wr,wm,wd),('prior_cap_daily_bottom10_inclusive',3,ret,refcap[:,None],D)]:
   i=dd.searchsorted(f'{y-w}-01-01');j=dd.searchsorted(f'{y}-01-01');z=x[i:j];q=np.nanquantile(m[i:j],.1,axis=0);mask=m[i:j]<=q;score,_=mean_mask(z,mask);bet,_=moments(z,np.broadcast_to(m[i:j],z.shape),np.ones(z.shape,bool));ok=eligible&np.isfinite(z).all(0)
   for h in H:
    if y+h>2026:continue
    f=slice(t,dates.searchsorted(f'{y+h}-01-01'))
    for target,arr in [('abs',r),('innovation',innov),('level',eps),('positive',np.where(np.isfinite(r),r>0,np.nan))]:
     future,_=mean_mask(arr[f],rr[f],2)
     for u,uu in [('SP',np.arange(len(names))<n),('World',np.arange(len(names))>=n)]:
      sel=ok&uu&np.isfinite(future)&np.isfinite(score)&np.isfinite(bet)
      a,c=ic(score[sel],future[sel]);b,_=ic(-bet[sel],future[sel]);rows.append((u,y,w,h,k,target,c,a,b))
 pd.DataFrame(rows,columns=['universe','origin','lookback','horizon','method','target','n','ic','matched_beta_ic']).to_csv(O/'prior_control_origin.csv',index=False)
if __name__=='__main__':
 verify();synthetic();episode_audit();prior_controls()

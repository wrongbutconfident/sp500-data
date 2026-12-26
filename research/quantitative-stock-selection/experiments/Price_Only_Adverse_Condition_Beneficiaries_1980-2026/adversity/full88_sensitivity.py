"""Evaluate the locked methods on all 88 (including royalty examples) without tuning."""
src=open('experiment.py').read();exec(src[:src.index('rows=[]')])
R=U['World88'][pd.read_csv('candidates.csv').Symbol.tolist()].sort_index(axis=1)
W=pd.read_csv('locked_methods.csv')
r=[]
for ref in ['cap','equal']:
 bars={f:aggregate(pd.concat([B[ref].rename('__market__'),R],axis=1),f) for f in freqs}
 for year in range(2011,2026):
  origin=pd.Timestamp(year,1,1);h10=R.loc[(R.index>=origin-pd.DateOffset(years=10))&(R.index<origin)];good=h10.notna().all()&h10.std().gt(0);names=R.columns[good].tolist()
  if len(names)<10:continue
  for a in W[W.reference==ref].itertuples():
   b=bars[a.frequency].loc[str(year-a.lookback):str(year-1),['__market__']+names]
   m=b.iloc[:,0].to_numpy();x=b.iloc[:,1:].to_numpy();s,n,_=stats(x,m,a.q)
   pred=s[0] if a.metric=='abs' else s[2] # both controls ordinary neg beta
   if a.metric not in ('abs','ordinary_neg_beta'):raise ValueError(a.metric)
   for h in Hs:
    if year+h>2026:continue
    f=bars['M'].loc[str(year):str(year+h-1),['__market__']+names];xx=f.iloc[:,1:].to_numpy();mm=f.iloc[:,0].to_numpy();fs,nf,_=stats(xx,mm,.2);target=fs[0];target[~np.isfinite(xx).all(axis=0)]=np.nan
    if nf<2:continue
    ev=evaluate(pred,target,np.full_like(pred,np.nan))
    r.append((ref,year,h,a.type,*ev))
D=pd.DataFrame(r,columns=['reference','origin','horizon','type','n','ic','top_future','lift','positive_hit','spread','persistence'])
D.to_csv('full88_locked_sensitivity.csv',index=False)
print(D.groupby(['reference','type','horizon'])[['ic','top_future','lift','positive_hit']].mean().round(4).to_string())

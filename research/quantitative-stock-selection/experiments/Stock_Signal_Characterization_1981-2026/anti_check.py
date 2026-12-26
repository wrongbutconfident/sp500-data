from run import *
def main2(uname):
 R=pd.read_parquet(P/('sp500_returns.parquet' if uname=='SP500' else 'world_returns.parquet')).sort_index(axis=1)
 M=pd.read_parquet(P/'membership.parquet');idx=R.index;names=R.columns;X=R.to_numpy(float);rows=[]
 for y in range(2011,2026):
  a=idxat(idx,y);p=idxat(idx,y-11);e=idxat(idx,min(2026,y+5));past=X[p:a]
  eligible=np.isfinite(past).all(axis=0)&(np.std(past,axis=0)>0)&~names.isin(DIAG)
  if uname=='SP500':
   dt=idx[a];roster=set(M.loc[(M.start<=dt)&(M.end.isna()|(M.end>dt)),'ticker']);eligible&=names.isin(roster)
  ids=np.flatnonzero(eligible);n=len(ids)
  if n<10:continue
  rr=X[p:e,ids];r=np.log1p(np.nan_to_num(rr,nan=0));x,tr,sl=preprocess(r)
  pairs,_=make_pairs(n,0,np.random.default_rng(SEED+y))
  # Same pairs sampled before observing returns; choose groups from history alone.
  def ft(s,t):
   mm,_=block(r,x,tr,sl,s,t)
   return {k:features(mm[k].astype(np.float32),pairs,wave=False) for k in ['raw_return','rolling_level','kalman_level','linear_level']}
  fut={}
  for h in H:
   if y+h<=2026:
    b=idxat(idx,y+h)-p;fut[h]=(ft(a-p,b),np.isfinite(rr[a-p:b]).all(axis=0)[pairs].all(axis=1))
  for L in [5,10]:
   aa=ft(idxat(idx,y-L)-p,a-p);raw=aa['raw_return'][('ordinary','all')][1];k=max(1,int(np.ceil(len(pairs)*.1)))
   for h,(bb,valid) in fut.items():
    for mode,af in aa.items():
     for key,(pow,v) in af.items():
      if key not in bb[mode] or v is None:continue
      w=bb[mode][key][1];score=-v[1];base=-raw[1]
      # Predetermined, not selected among surviving pairs
      groups={'all':np.arange(len(pairs)),'spectral_top10':np.argsort(-score,kind='stable')[:k],'daily_corr_top10':np.argsort(-base,kind='stable')[:k],
              'negative_band':np.flatnonzero(v[1]<0),'negative_band_high_coherence':np.flatnonzero((v[1]<0)&(v[4]>=.5))}
      for label,ii in groups.items():
       obs=ii[valid[ii]]
       if not len(obs):
        rows.append((uname,y,L,h,mode,*key,label,len(ii),0,*([np.nan]*6)));continue
       # apply historical amplitude weights, both comparator groups use same per-pair weights
       a1=np.sqrt(v[7,obs]);a2=np.sqrt(v[6,obs])
       can=-2*a1*a2*w[0,obs]/np.maximum(a1*a1*w[6,obs]+a2*a2*w[7,obs],1e-30)
       rows.append((uname,y,L,h,mode,*key,label,len(ii),len(obs),np.mean(v[1,obs]),np.mean(w[1,obs]),np.mean(w[1,obs]<0),np.mean(can),np.mean(v[4,obs]),np.mean(w[4,obs])))
  if y%5==0:print(uname,y,flush=True)
 pd.DataFrame(rows,columns=['universe','origin','lookback','horizon','mode','estimator','band','group','selected','observed','past_corr','future_corr','future_negative_fraction','future_cancellation','past_coherence','future_coherence']).to_csv(uname+'_antiphase.csv.gz',index=False,compression='gzip')
if __name__=='__main__':main2(sys.argv[1])

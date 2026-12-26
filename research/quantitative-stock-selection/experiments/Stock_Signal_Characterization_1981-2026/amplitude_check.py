from run import *
def run(uname):
 R=pd.read_parquet(P/('sp500_returns.parquet' if uname=='SP500' else 'world_returns.parquet')).sort_index(axis=1)
 M=pd.read_parquet(P/'membership.parquet');idx=R.index;names=R.columns;X=R.to_numpy(float);rows=[]
 modes=['raw_return','linear_level','rolling_level','ew_level','kalman_level']
 pair=np.array([[0,1]])
 for y in range(1981,2026):
  a=idxat(idx,y);p=idxat(idx,y-11);e=idxat(idx,min(2026,y+5));past=X[p:a]
  if len(past)<2600:continue
  ok=np.isfinite(past).all(axis=0)&(np.std(past,axis=0)>0)&~names.isin(DIAG)
  if uname=='SP500':
   dt=idx[a];roster=set(M.loc[(M.start<=dt)&(M.end.isna()|(M.end>dt)),'ticker']);ok&=names.isin(roster)
  ids=np.flatnonzero(ok)
  if len(ids)<10:continue
  rr=X[p:e,ids];r=np.log1p(np.nan_to_num(rr,nan=0));x,tr,sl=preprocess(r)
  def feat(start,end):
   mm,_=block(r,x,tr,sl,start,end)
   return {k:features(mm[k].astype(np.float32),pair,wave=False) for k in modes}
  future={}
  for h in H:
   if y+h<=2026:
    b=idxat(idx,y+h)-p;future[h]=(feat(a-p,b),np.isfinite(rr[a-p:b]).all(axis=0))
  for L in LOOK:
   aa=feat(idxat(idx,y-L)-p,a-p)
   for h,(bb,ok) in future.items():
    vol=np.sqrt(aa['raw_return'][('ordinary','all')][0][ok])
    for mode in modes:
     for typ in ['fourier','welch']:
      keys=[k for k in aa[mode] if k in bb[mode] and k[0]==typ]
      if not keys:continue
      u=np.array([aa[mode][k][0][ok] for k in keys]);v=np.array([bb[mode][k][0][ok] for k in keys])
      un=u/np.maximum(u.sum(axis=0),1e-30);vn=v/np.maximum(v.sum(axis=0),1e-30)
      for j,k in enumerate(keys):
       amp=rho(np.sqrt(u[j]),np.sqrt(v[j]));baseline=rho(vol,np.sqrt(v[j]));share=rho(un[j],vn[j]) if len(keys)>1 else np.nan
       rows.append((uname,y,L,h,mode,typ,k[1],int(ok.sum()),amp,baseline,amp-baseline,share,np.nan,np.nan))
      if len(keys)>1:
       period=np.array([np.sqrt(float(k[1].split('-')[0])*float(k[1].split('-')[1][:-1])) for k in keys]);logperiod=np.log(period)
       cent=rho(logperiod@un,logperiod@vn);dom=np.mean(un.argmax(axis=0)==vn.argmax(axis=0));null=np.mean(un.argmax(axis=0)==np.roll(vn.argmax(axis=0),1))
       rows.append((uname,y,L,h,mode,typ,'shape',int(ok.sum()),np.nan,np.nan,np.nan,np.nan,cent,dom-null))
  if y%10==0:print(uname,y,flush=True)
 pd.DataFrame(rows,columns=['universe','origin','lookback','horizon','mode','estimator','band','n','amplitude_ic','raw_vol_ic','incremental_ic','share_ic','centroid_ic','dominant_band_lift']).to_parquet(uname+'_amplitude_check.parquet',index=False)
if __name__=='__main__':run(sys.argv[1])

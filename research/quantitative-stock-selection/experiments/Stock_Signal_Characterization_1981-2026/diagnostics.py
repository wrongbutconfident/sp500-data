from run import *
R=pd.read_parquet(P/'world_returns.parquet').sort_index(axis=1);B=pd.read_parquet(P/'benchmark_returns.parquet');M=pd.read_parquet(P/'membership.parquet')
idx=R.index;a=idxat(idx,2026);p=idxat(idx,2015);core=R.iloc[p:a].notna().all()&~R.columns.isin(DIAG)
rows=[];growth=[];latest=[]
for L in LOOK:
 s=idxat(idx,2026-L);t=idxat(idx,2025-L);z=R.iloc[t:a];ds=[i for i in sorted(DIAG) if i in z and z[i].notna().all()]
 if not ds:continue
 cohort=z.loc[:,core].mean(axis=1).rename('World84_cohort')
 d=pd.concat([z[ds],cohort,B.loc[z.index,['cap','equal']]],axis=1)
 d=d.loc[:,d.notna().all()];names=d.columns;pair=np.array([(i,j) for i in range(len(names)) for j in range(i+1,len(names)) if names[i] in DIAG or names[j] in DIAG])
 r=np.log1p(d.to_numpy());x,tr,sl=preprocess(r);f,g=window(r,x,tr,sl,s-t,len(r),pair,MODES)
 for key,v in g.items():
  growth.extend((L,names[j],key,v[j],np.expm1(v[j])) for j in range(len(names)))
 for mode,af in f.items():
  for (typ,band),(pow,v) in af.items():
   latest.extend((L,names[j],mode,typ,band,pow[j]) for j in range(len(names)))
   if v is not None:
    for j,(i,k) in enumerate(pair):rows.append((L,mode,typ,band,names[i],names[k],*v[:,j]))
pd.DataFrame(rows,columns=['lookback','mode','estimator','band','ticker_a','ticker_b','covariance','corr','band_coherence','phase','coherence','cancellation','power_a','power_b']).to_csv('diagnostic_Jan2026.csv',index=False)
pd.DataFrame(latest,columns=['lookback','ticker','mode','estimator','band','power']).to_csv('diagnostic_powers_Jan2026.csv',index=False)
pd.DataFrame(growth,columns=['lookback','ticker','estimator','annual_log_growth','annualized_growth']).to_csv('diagnostic_growth_Jan2026.csv',index=False)
# latest growth for complete primary universe
allg=[]
for uname in ['SP500','World84']:
 d=pd.read_parquet(P/('sp500_returns.parquet' if uname=='SP500' else 'world_returns.parquet')).sort_index(axis=1)
 valid=d.iloc[p:a].notna().all()&~d.columns.isin(DIAG)
 if uname=='SP500':
  first=idx[a];roster=set(M.loc[(M.start<=first)&(M.end.isna()|(M.end>first)),'ticker']);valid&=d.columns.isin(roster)
 d=d.loc[:,valid].iloc[p:a];r=np.log1p(d.to_numpy());x,tr,sl=preprocess(r)
 for L in LOOK:
  s=idxat(idx,2026-L)-p;_,g=block(r,x,tr,sl,s,len(r))
  for key,v in g.items():
   allg.extend((uname,L,d.columns[j],key,v[j],np.expm1(v[j])) for j in range(len(v)))
pd.DataFrame(allg,columns=['universe','lookback','ticker','estimator','annual_log_growth','annualized_growth']).to_csv('latest_growth.csv',index=False)

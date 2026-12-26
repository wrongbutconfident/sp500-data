from pathlib import Path
exec(Path('run.py').read_text().split('for uname,R in U.items():')[0])
R=U['World84'].sort_index(axis=1);idx=R.index; X=R.to_numpy(float);names=R.columns
a=firstidx(idx,2026); p=firstidx(idx,2016)
core=np.isfinite(X[p:a]).all(axis=0)&(np.std(X[p:a],axis=0)>0)&~names.isin(D)
C=constructed(R,'World84')
rows=[]
for l in L:
 b=firstidx(idx,2026-l); valid=np.isfinite(X[b:a]).all(axis=0)&(np.std(X[b:a],axis=0)>0); di=names.isin(D)&valid
 ids=np.flatnonzero(core|di);xx=X[b:a,ids];dt=idx[b:a]
 for ref in ['cap','equal','loo','constructed']:
  mm=loo(xx,core[ids][None,:]) if ref=='loo' else C[b:a,ids] if ref=='constructed' else B[ref].iloc[b:a].to_numpy()[:,None]
  for f in F:
   for q,(ss,tail) in score(agg(xx,dt,f),agg(mm,dt,f)).items():
    for i,metric in enumerate(METHOD[9:] if q==1. else METHOD[:9]):
     for j in np.flatnonzero(di[ids]):
      v=ss[i,j];base=ss[i,core[ids]];base=base[np.isfinite(base)];rank=1+int((base>v).sum()) if np.isfinite(v) else np.nan
      rows.append((ref,l,f,q,metric,names[ids[j]],v,tail[j],len(base),rank))
pd.DataFrame(rows,columns=['reference','lookback','frequency','q','metric','ticker','score','tail_n','scored_core','rank_among_core_plus_example']).to_csv('diagnostic_per_lookback_Jan2026.csv.gz',index=False,compression='gzip')

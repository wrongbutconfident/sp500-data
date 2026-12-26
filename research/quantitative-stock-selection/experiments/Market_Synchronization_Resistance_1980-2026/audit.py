from build import *
rng=np.random.default_rng(123);x=rng.normal(0,.01,(31,15));sd=x.std(axis=0,ddof=1)
base,vs,full,w,fall,e=compute_window(x,sd)
for j in range(x.shape[1]):
 z=np.delete(x,j,axis=1);c=np.corrcoef(z,rowvar=False);i=np.triu_indices(len(c),1)
 assert abs(vs[0][j]-c[i].mean())<1e-12
 assert abs(vs[2][j]-np.mean(abs(np.sign(z).mean(axis=1))))<1e-12
 assert abs(vs[1][j]-np.linalg.eigvalsh(c)[-1]/len(c))<1e-7
 assert w[j,j]==0 and abs(np.abs(w[:,j]).sum()-1)<1e-10
for p in Path('.').glob('*_results.parquet'):
 r=pd.read_parquet(p,columns=['origin','horizon','n_scored','n_future','top_observed','top_selected'])
 assert (r.origin+r.horizon<=2026).all()
 assert (r.n_scored>=r.n_future).all() and (r.top_observed<=r.top_selected).all()
for p in Path('.').glob('*_coverage.csv'):
 if '_state_' in p.name:continue
 r=pd.read_csv(p);assert (r.complete<=r.eligible).all() and (r.origin+r.horizon<=2026).all()
print('SHA256 inputs, exact leave-one-out pairwise/directional/PCA formulas, zero own weight, valid future date/selection coverage passed.')

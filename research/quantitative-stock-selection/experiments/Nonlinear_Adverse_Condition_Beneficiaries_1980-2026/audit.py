# Synthetic regression and leave-one-out tests; audit saved temporal/coverage invariants.
from pathlib import Path
import numpy as np,pandas as pd
# Load definitions only; don't execute the research loops.
exec(Path('run.py').read_text().split('for uname,R in U.items():')[0])
rng=np.random.default_rng(7)
m=np.linspace(-.05,.05,501)[:,None]
x=np.hstack([.001+.2*m,.001+.2*m+2*np.maximum(-m,0),.001+.2*m+20*m*m])
s=score(x,m)
assert abs(s[.2][0][4,0])<1e-12
assert abs(s[.2][0][5,0])<1e-12
assert s[.2][0][6,1]>0
assert s[.2][0][7,1]>0
assert s[1.][0][0,2]>s[1.][0][0,0]+.001
z=np.array([[.01,.02,.03],[.04,.05,.06]])
assert np.allclose(loo(z,np.ones((1,3),bool)),[[.025,.02,.015],[.055,.05,.045]])
assert np.isclose(loo(z,np.array([[1,1,0]],bool))[0,2],.015)
for p in Path('.').glob('*_origins.parquet'):
 r=pd.read_parquet(p)
 assert (r.origin+r.horizon<=2026).all()
 assert (r.n_scored<=r.eligible).all()
 assert (r.n_future<=r.n_scored).all()
 assert (r.top_n<=r.n_scored).all()
 for c in r.columns:
  if c.endswith('_top_observed'):assert (r[c]<=r.top_n).all()
for p in Path('.').glob('constructed_*.csv'):
 x=pd.read_csv(p);assert x.groupby('year').size().max()<=50
print('Synthetic exact-linear residual, asymmetric and quadratic directions, LOO, time bounds and selection coverage passed.')

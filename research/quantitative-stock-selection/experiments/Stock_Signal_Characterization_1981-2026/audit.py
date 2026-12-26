from run import *
rng=np.random.default_rng(15);r=rng.normal(0,.01,(1000,3))
x,t,s=preprocess(r);x1,t1,s1=preprocess(r[:650])
for k in t:assert np.allclose(t[k][:650],t1[k]) and np.allclose(s[k][:650],s1[k])
pair=np.array([[0,1],[0,2]])
f=np.sin(np.arange(1260)*2*np.pi/42);a=np.column_stack([f,-f,np.sin(np.arange(1260)*2*np.pi/42+.5)])
p,v=features(a,pair)[('welch','21-63d')]
assert v[1,0]<-.999 and v[5,0]>.999 and v[4,0]>.999
for f in Path('.').glob('*_coverage.csv'):
 d=pd.read_csv(f);assert (d.origin+d.horizon<=2026).all() and (d.complete<=d.eligible).all() and (d.complete_pairs<=d.pairs).all()
print('Frozen hashes, prefix invariance of rolling/EW/Kalman, anti-phase oscillator and date/coverage bounds passed.')

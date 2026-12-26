from experiment import *
import itertools
def main():
 l=lib();rng=np.random.default_rng(43)
 for n in [3,7,9]:
  x=rng.normal(size=(n,n));Q=np.ascontiguousarray(x@x.T+np.eye(n)*.1)
  counts=list(range(1,n+1));sel,curve=select(l,Q,counts)
  vals=[]
  for k,s in zip(counts,sel):
   assert len(set(s))==k;vals.append(Q[np.ix_(s,s)].mean())
  assert Q[np.ix_(sel[-1],sel[-1])].mean()<=min(vals)+1e-9
  exact=min(Q[np.ix_(i,i)].mean() for k in counts for i in itertools.combinations(range(n),k))
  w=np.full(n,1/n);w,c,it=weighted(l,Q,w,1.)
  assert c[0]<=exact+1e-10 and c[1]<=exact+1e-9 and c[1]-c[0]<1e-8
 print('Variable size dominates fixed candidates; continuous bounds checked against all discrete combinations (3/7/9 names).')
 Q=np.diag([1.,2.,4.,8.]);w,c,it=weighted(l,Q,np.full(4,.25),1.);expect=(1/Q.diagonal())/(1/Q.diagonal()).sum();assert np.allclose(w,expect,atol=1e-8)
 w,c,it=weighted(l,Q,np.full(4,.25),.4);assert np.allclose(w,[.4,.6*4/7,.6*2/7,.6/7],atol=1e-7)
 assert w.max()<=.4+1e-10 and c[1]-c[0]<1e-8
 Q=np.eye(5);sel,curve=select(l,Q,list(range(1,6)));assert len(sel[-1])==5
 w,c,it=weighted(l,Q,np.ones(5)/5,1.);assert np.allclose(w,0.2)
 print('Known inverse-variance, capped and independent equal-risk cases passed.')
 # Controlled negative correlations demonstrate that optimal cardinality need not be largest.
 Q=np.array([[1.,-.99,0.],[-.99,1.,0.],[0.,0.,100.]])
 sel,curve=select(l,Q,[1,2,3]);assert set(sel[-1])=={0,1}
 print('Negative-correlation pair correctly beats adding high-risk asset.')
 # Weighted execution: start 60/40; asset 0 rises 10%; forced removal at prior mark.
 ctx=l.create_size(3,1);targets=np.array([[0,1,-1]],np.int32);weights=np.array([[.6,.4,0.]]);equal=np.array([0],np.uint8)
 g=np.ones(3,np.uint8);a=g.copy();out=np.zeros((1,20))
 l.execute_size(ctx,np.ones(3),g,g,a,1,targets,weights,equal,out)
 assert np.isclose(out[0,0],1) and np.isclose(out[0,2],1) and out[0,3]==2
 l.execute_size(ctx,np.array([1.1,1.,1.]),g,g,a,0,targets,weights,equal,out)
 assert np.isclose(out[0,0],1.06) and out[0,7]==0
 a[0]=0;g[0]=0;l.execute_size(ctx,np.ones(3),g,np.ones(3,np.uint8),a,0,targets,weights,equal,out)
 assert out[0,10]==1 and out[0,11]==1 and np.isclose(out[0,4],.66/1.06)
 l.execute_size(ctx,np.ones(3),g,g,a,0,targets,weights,equal,out)
 assert np.isclose(out[0,4],0.) and out[0,3]==1 and out[0,19]==1
 l.destroy_size(ctx)
 print('Weighted execution: 60/40 NAV, forced stale exit and subsequent renormalization/deadband passed.')
if __name__=='__main__':main()

from experiment import *
import itertools
def main():
 rng=np.random.default_rng(71);lib=library()
 for seed in range(8):
  x=rng.normal(size=(5,5,5));stack=x@x.transpose(0,2,1)
  k=2;ids=np.array([0,1],np.int32);seeds=np.array([[0,1],[2,3]],np.int32);out=np.empty(k,np.int32)
  for lam in [0,.5,1.]:
   obj=lib.uncertainty_select(5,5,k,np.ascontiguousarray(stack),seeds,len(seeds),lam,out)
   actual=objective(risks(stack,out),lam);exact=min(objective(risks(stack,np.array(i)),lam) for i in itertools.combinations(range(5),k))
   lb,upper,_=certificate(stack,out,lam)
   assert lb<=exact+1e-10 and exact<=upper+1e-10 and np.isclose(actual,obj)
   assert actual<=min(objective(risks(stack,i),lam) for i in seeds)+1e-10
 print('24 synthetic exhaustive-enumeration certificates valid; C++ objective and seed domination verified')
 raw=rng.normal(size=(400,5));sc=np.arange(1,6)/10
 a=bootstrap(raw,sc,12,12);b=bootstrap(raw,sc,12,12)
 assert np.array_equal(a,b) and np.linalg.eigvalsh(a).min()>=-1e-10
 print('bootstrap deterministic and PSD')
 hist=[dict(blocks=12,relative_boot=.1,relative_error=.2,global_error=x) for x in [-.2,-.1,0.,.1,.2]]
 assert calibrate(hist[:4])==(12,0.,0.,4);assert calibrate(hist)[0]==3
 sf,e=scales(hist,a,[np.array([0,1]),np.array([2,3])],10)
 assert np.all(sf>0) and np.linalg.eigvalsh(a*sf[:,None,None]).min()>=-1e-10
 print('cold start, adaptive blocks and positive scaling verified')
 # Competing risk scenarios: prefer certain lower-variance pair rather than fragile single-scenario minimum.
 z=np.array([np.diag([1.,1.,3.,3.]),np.diag([9.,9.,3.,3.])])
 assert objective(risks(z,np.array([2,3])),1)<objective(risks(z,np.array([0,1])),1)
 print('risk penalty distinguishes stable from unstable portfolio')
if __name__=='__main__':main()

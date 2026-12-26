from run import *
rng=np.random.default_rng(1701);n=252*16;nc=128;tt=np.arange(n)[:,None];pairs=np.column_stack([np.arange(nc),np.arange(nc,2*nc)])
rows=[]
for kind in ['independent_walk','correlated_noise','oscillator_antiphase','oscillator_phase_flip','correlation_regime_flip']:
 e=rng.normal(0,.01,(n,nc));f=rng.normal(0,.01,(n,nc))
 if kind=='independent_walk':a=e;b=f
 elif kind=='correlated_noise':a=e;b=.6*e+.8*f
 elif kind=='correlation_regime_flip':
  rho=np.where(tt<252*11,.6,-.6);a=e;b=rho*e+.8*f
 else:
  theta=rng.uniform(0,2*np.pi,(1,nc));osc=.08*np.sin(2*np.pi*tt/42+theta)
  # Fixed phase relationship before origin, independent phase flip after transition.
  phase=np.where(tt<252*11,np.pi,0) if kind=='oscillator_phase_flip' else np.pi
  other=.08*np.sin(2*np.pi*tt/42+theta+phase)
  a=np.diff(osc,axis=0,prepend=osc[:1])+.002*e/.01
  b=np.diff(other,axis=0,prepend=other[:1])+.002*f/.01
 r=np.column_stack([a,b])+.00025;x,tr,sl=preprocess(r)
 for L in [2,5,10]:
  aa,_=window(r,x,tr,sl,252*(11-L),252*11,pairs,MODES)
  bb,_=window(r,x,tr,sl,252*11,252*16,pairs,MODES)
  for mode,af in aa.items():
   for k,(p,v) in af.items():
    if v is None or k not in bb[mode]:continue
    q,w=bb[mode][k];phase,null,err=circ(v[3],w[3])
    rows.append((kind,L,5,mode,*k,np.mean(v[4]),np.quantile(v[4],.95),np.mean(v[4]>.5),np.mean(v[1]),np.mean(w[1]),phase,null,err,np.mean(v[5]),np.mean(w[5]),np.mean(p),np.mean(q)))
 print(kind,flush=True)
pd.DataFrame(rows,columns=['control','lookback','horizon','mode','estimator','band','mean_coherence','coherence_p95','fraction_coh_gt_half','past_normalized_cov','future_normalized_cov','phase_alignment','phase_null','phase_error_deg','past_cancel','future_cancel','past_power','future_power']).to_csv('synthetic_controls.csv',index=False)

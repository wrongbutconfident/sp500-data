from run import *
rng=np.random.default_rng(144);n=1260;nc=128;t=np.arange(n)[:,None];e=rng.normal(0,.01,(n,nc));f=rng.normal(0,.01,(n,nc));theta=rng.uniform(0,2*np.pi,(1,nc))
rows=[]
for kind,x in [('independent_walk',np.cumsum(np.column_stack([e,f]),axis=0)),('known_oscillator',np.column_stack([.08*np.sin(2*np.pi*t/42+theta)+.002*e/.01,-.08*np.sin(2*np.pi*t/42+theta)+.002*f/.01]))]:
 x=signal.detrend(x,axis=0)
 for lo,hi,_ in BANDS:
  period=np.sqrt(lo*hi);sigma=6*period/(2*np.pi);radius=int(np.ceil(3*sigma));step=max(1,int(period/4))
  if n<2*radius+4*period:continue
  tt=np.arange(-radius,radius+1);kernel=np.exp(1j*2*np.pi*tt/period)*np.exp(-.5*(tt/sigma)**2);kernel-=kernel.mean();kernel/=np.sqrt(np.sum(abs(kernel)**2))
  wav=signal.fftconvolve(x,kernel[:,None],mode='same',axes=0)[radius:n-radius:step]
  q=abs(wav)**2;cp=wav[:,:nc]*wav[:,nc:].conj()
  for cycles in [2,4,8,16]:
   width=max(3,int(round(cycles*period/step)))
   if len(wav)<2*width:continue
   s=ndimage.uniform_filter1d(q,width,axis=0,mode='nearest');cross=ndimage.uniform_filter1d(cp.real,width,axis=0,mode='nearest')+1j*ndimage.uniform_filter1d(cp.imag,width,axis=0,mode='nearest')
   z=(abs(cross)**2/np.maximum(s[:,:nc]*s[:,nc:],1e-30)).mean(axis=0)
   rows.append((kind,f'{lo}-{hi}d',cycles,np.mean(z),np.quantile(z,.95),np.mean(z>.5)))
pd.DataFrame(rows,columns=['control','band','smoothing_cycles','mean_coherence','p95','fraction_gt_half']).to_csv('wavelet_smoothing_sensitivity.csv',index=False)

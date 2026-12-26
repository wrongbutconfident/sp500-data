"""Deterministic univariate mean-shift detectors on log increments, not log levels."""
import numpy as np

def scan(x, min_size):
    """Pooled-variance two-mean likelihood ratio, scanning candidate boundaries.
    Boundary k means x[k] is first observation in new segment.
    """
    x=np.asarray(x,float); n=len(x)
    if n<2*min_size: return 0., None
    k=np.arange(min_size,n-min_size+1)
    s=np.r_[0.,np.cumsum(x)]; q=np.r_[0.,np.cumsum(x*x)]
    sse0=max(q[-1]-s[-1]**2/n,0.)
    sse1=np.maximum(q[k]-s[k]**2/k+q[-1]-q[k]-(s[-1]-s[k])**2/(n-k),0.)
    if sse0<=1e-20: return 0.,None
    scores=n*np.log(sse0/np.maximum(sse1, max(1e-20,sse0*1e-12)))
    j=int(np.argmax(scores)); return float(max(0,scores[j])),int(k[j])

def online(x, min_size, threshold):
    """Immutable alarm log and causal drift estimates, one pass over prefixes.
    Upon alarm reuse only observations from estimated new start; never rewrite past output.
    """
    x=np.asarray(x,float); start=0; events=[]; estimates=np.empty(len(x)); starts=np.empty(len(x),int)
    for endpoint in range(1,len(x)+1):
        score,k=scan(x[start:endpoint],min_size)
        if k is not None and score>threshold:
            start+=k
            events.append(dict(boundary=start,alarm=endpoint-1,score=score))
        estimates[endpoint-1]=x[start:endpoint].mean()
        starts[endpoint-1]=start
    return events,estimates,starts

def retrospective(x,min_size,penalty):
    """Global optimum for piecewise constant drift and common variance.
    Variance estimated from full record, so deliberately retrospective only.
    """
    x=np.asarray(x,float); n=len(x)
    if n<2*min_size: return []
    v=max(float(x.var()),1e-15)
    s=np.r_[0.,np.cumsum(x)]; q=np.r_[0.,np.cumsum(x*x)]
    f=np.full(n+1,np.inf); f[0]=-penalty
    prev=np.full(n+1,-1,int)
    for end in range(min_size,n+1):
        k=np.arange(0,end-min_size+1)
        cost=(q[end]-q[k]-(s[end]-s[k])**2/(end-k))/v
        total=f[k]+cost+penalty
        best=int(np.argmin(total)); f[end]=total[best]; prev[end]=k[best]
    out=[]; cur=n
    while prev[cur]>0:
        cur=prev[cur];out.append(int(cur))
    return out[::-1]

def calibrate(n,min_size,reps=250,seed=9871):
    """95th percentile of max prefix scan under a Gaussian no-change null.
    Horizon-specific, set ex ante; scale and offset invariant.
    """
    rng=np.random.default_rng(seed)
    maxima=[]
    for _ in range(reps):
        x=rng.normal(size=n)
        maxima.append(max(scan(x[:t],min_size)[0] for t in range(2*min_size,n+1)))
    return float(np.quantile(maxima,.95,method='higher'))

def synthetic(n,min_size,threshold,reps=200,seed=120):
    """Independent seeded evaluation with known break, null, shock and model violations."""
    rng=np.random.default_rng(seed); results=[]
    for scenario in ('null','drift_shift_0.5sd','drift_shift_1sd','level_jump_5sd','temporary_shock','variance_shift','ar1_null'):
        total=early=detected=0; delays=[]; errors=[]; false_counts=[]
        tau=n//2
        for _ in range(reps):
            x=rng.normal(size=n)
            if scenario=='drift_shift_0.5sd': x[tau:]+=.5
            elif scenario=='drift_shift_1sd': x[tau:]+=1
            elif scenario=='level_jump_5sd': x[tau]+=5
            elif scenario=='temporary_shock': x[tau]+=5; x[tau+min_size]-=5
            elif scenario=='variance_shift': x[tau:]*=2
            elif scenario=='ar1_null':
                for i in range(1,n): x[i]+=.4*x[i-1]
            ev,_,_=online(x,min_size,threshold)
            total+=bool(ev); early+=any(v['alarm']<tau for v in ev)
            after=[v for v in ev if v['alarm']>=tau]
            if after:
                detected+=1; delays.append(after[0]['alarm']-tau);errors.append(abs(after[0]['boundary']-tau))
            false_counts.append(len(ev))
        results.append(dict(scenario=scenario,n=n,min_size=min_size,threshold=threshold,reps=reps,any_alarm=total/reps,pre_break_alarm=early/reps,post_break_alarm=detected/reps,median_delay_if_alarm=np.median(delays) if delays else None,median_boundary_error_if_alarm=np.median(errors) if errors else None,mean_alarms=np.mean(false_counts)))
    return results

"""Post-primary, exploratory fits. Four segments are imposed; not evidence of four regimes."""
from run import load, CONFIG, cluster, O
from regime import online, retrospective
import pandas as pd
import numpy as np
import json

def segmented(z,k=4,min_size=36):
    # Independent intercept/slope per segment; exact least squares dynamic programming.
    y=z.to_numpy(); n=len(y); t=np.arange(n,dtype=float)
    def cs(q):return np.r_[0.,np.cumsum(q)]
    T,Q,Y,Z,C=map(cs,(t,t*t,y,y*y,t*y))
    dp=np.full((k+1,n+1),np.inf); dp[0,0]=0
    prev=np.full((k+1,n+1),-1,int)
    for j in range(1,k+1):
        for end in range(j*min_size,n+1):
            i=np.arange((j-1)*min_size,end-min_size+1); w=end-i
            xx=Q[end]-Q[i]-(T[end]-T[i])**2/w
            yy=Z[end]-Z[i]-(Y[end]-Y[i])**2/w
            xy=C[end]-C[i]-(T[end]-T[i])*(Y[end]-Y[i])/w
            v=dp[j-1,i]+np.maximum(yy-xy**2/xx,0)
            best=np.argmin(v);dp[j,end]=v[best];prev[j,end]=i[best]
    bounds=[n]
    for j in range(k,0,-1):bounds.append(prev[j,bounds[-1]])
    bounds=bounds[::-1]
    return [(i,j,np.polyfit(t[i:j],y[i:j],1)[0]) for i,j in zip(bounds,bounds[1:])]

def main():
    _,m,a=load(); m['market_relative_tr']=m.adj_close/m.market_cap_index
    cfg=json.loads((O/'config.json').read_text()); rows=[]; sens=[]; clusters=[]
    for kind,frame,cols in [('monthly',m,['close','adj_close','market_relative_tr','pe']),('annual',a,['close','adj_close','eps','revenue_ps','ocf_ps','fcf_ps','pe'])]:
        for name in cols:
            z=np.log(frame[name].where(frame[name]>0)).dropna()
            for i,j,s in segmented(z,min_size=36 if kind=='monthly' else 4):
                rows.append(dict(frequency=kind,series=name,start=z.index[i].date(),end=z.index[j-1].date(),n=j-i,log_growth_pa=s*(12 if kind=='monthly' else 1)))
            x=z.diff().dropna(); d=x.index
            for factor in [.5,.75,1.]:
                th=cfg['thresholds'][kind]*factor
                ev,_,_=online(x,CONFIG[kind]['min_size'],th)
                for method,ee in [('online',ev),('retrospective',[dict(boundary=b,alarm=None) for b in retrospective(x,CONFIG[kind]['min_size'],th)])]:
                    for e in ee:
                        sens.append(dict(factor=factor,frequency=kind,series=name,method=method,boundary=str(d[e['boundary']].date()),alarm=str(d[e['alarm']].date()) if e['alarm'] is not None else None))
    pd.DataFrame(rows).to_csv(O/'forced_four_segments.csv',index=False)
    pd.DataFrame(sens).to_csv(O/'threshold_sensitivity.csv',index=False)
    for factor in [.5,.75,1.]:
        cl,_=cluster(m,[e for e in sens if e['factor']==factor and e['frequency']=='monthly']);cl['factor']=factor;clusters.append(cl)
    forced=[dict(series=e['series'],method='retrospective',boundary=str(e['start']),alarm=None) for e in rows if e['frequency']=='monthly' and e['start']!=m[e['series']].dropna().index[0].date()]
    cl,_=cluster(m,forced);cl=cl[cl.method=='retrospective'].copy();cl['factor']='forced4';clusters.append(cl)
    pd.concat(clusters).to_csv(O/'exploratory_clustering.csv',index=False)
if __name__=='__main__':main()

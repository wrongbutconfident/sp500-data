import argparse,pathlib,ctypes as ct,hashlib,json,zipfile,xml.etree.ElementTree as E
import numpy as np,pandas as pd
P=pathlib.Path
COST=[0,1,5,10,25,50]
def h(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read_ods(path):
 ns={'t':'urn:oasis:names:tc:opendocument:xmlns:table:1.0','p':'urn:oasis:names:tc:opendocument:xmlns:text:1.0'}
 with zipfile.ZipFile(path) as z:root=E.fromstring(z.read('content.xml'))
 rows=[]
 for row in root.findall('.//t:table/t:table-row',ns):
  x=[' '.join(p.itertext()) for c in row.findall('t:table-cell',ns) for p in c.findall('p:p',ns)]
  if x and x[0]!='Symbol':rows.append(x[:2])
 out=pd.DataFrame(rows,columns=['ticker','company']);assert len(out)==58 and out.ticker.nunique()==58
 return out
def main():
 p=argparse.ArgumentParser()
 for n in ['cache','prices','inputs','ods','prior','out']:p.add_argument('--'+n,required=True)
 a=p.parse_args();c=P(a.cache);o=P(a.out);o.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((c/'manifest.json').read_text());assert h(a.prices)==manifest['price_sha256']=='188b004a9a226105a4ceda00b1cd24a4c825297ce68e3028934479221eca9b68'
 for f,d in manifest['prior_inputs'].items():assert h(P(a.inputs)/f)==d
 assert h(P(a.inputs)/'membership_intervals.parquet')==manifest['membership_sha256']
 names=np.load(c/'tickers.npy');roster=read_ods(a.ods);assert set(roster.ticker)<=set(names);ids=np.flatnonzero(np.isin(names,roster.ticker));syms=names[ids];N=len(ids);roster.to_csv(o/'input_tickers.csv',index=False)
 dates=pd.DatetimeIndex(np.load(c/'dates.npy'));r=np.ascontiguousarray(np.load(c/'returns.npy',mmap_mode='r')[:,ids]);F=np.ascontiguousarray(np.load(c/'factor.npy',mmap_mode='r')[:,ids]);G=np.ascontiguousarray(np.load(c/'good.npy',mmap_mode='r')[:,ids]);A=np.ascontiguousarray(np.load(c/'active.npy',mmap_mode='r')[:,ids]);rf=np.load(c/'rf.npy')
 m=dates.to_period('M');month=np.r_[True,m[1:]!=m[:-1]];base=pd.DatetimeIndex(np.where(month,m.start_time.to_numpy(),dates.to_numpy()));starts={y:dates.searchsorted(base-pd.DateOffset(years=y)) for y in [1,2,3]};flags=month.astype(np.int32)*4|(month&(dates.month==1)).astype(np.int32)*32
 miss=np.vstack([np.zeros((1,N),np.int32),np.cumsum(~np.isfinite(r),axis=0,dtype=np.int32)])
 lo3=starts[3];counts=np.zeros((len(dates),2),int)
 for d in np.flatnonzero(month&(dates.year>=1981)):
  ok=miss[d]-miss[lo3[d]]==0;counts[d]=[ok.sum(),(ok&A[d].astype(bool)).sum()]
 ix=np.flatnonzero(month&(dates.year>=1981));pd.DataFrame(dict(date=dates[ix],eligible_traded=counts[ix,0],eligible_member=counts[ix,1])).to_csv(o/'eligibility.csv',index=False)
 identity=[]
 for j,t in enumerate(syms):
  v=np.flatnonzero(G[:,j]);u=np.flatnonzero(A[:,j]);identity.append((t,roster.set_index('ticker').loc[t,'company'],dates[v[0]],dates[v[-1]],dates[u[0]],dates[u[-1]],int(G[:,j].sum())))
 pd.DataFrame(identity,columns=['ticker','company','first_actual_price','last_actual_price','first_member_day','last_member_day','actual_quote_days']).to_csv(o/'identity_audit.csv',index=False)
 lib=ct.CDLL(str(P(__file__).resolve().parent/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
 lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.step.argtypes=[ct.c_void_p,ct.c_int,dp,ip,bp,dp,bp,bp,bp,ct.c_int,ip,dp,ip,ip,ip,dp,ip];lib.step.restype=None
 # Fixed configurations; no new threshold search.
 rules1=[('adaptive50',4,.0025,3,0,50),('adaptive25',4,.0025,3,0,25),('calendar_month50',4,0,1,1,50),('calendar_annual50',32,0,1,1,50),('calendar_month25',4,0,1,1,25),('calendar_annual25',32,0,1,1,25),('equal_all_month',4,0,1,2,58),('equal_all_annual',32,0,1,2,58)]
 rules2=[('minvar2y_annual50',32,0,1,1,50),('minvar2y_annual25',32,0,1,1,25)]
 summary=[];ann=[];endhold=[];events=[];paths={}
 cap=pd.read_csv(P(a.inputs)/'cap_weighted_total_return.csv').set_index('year').annual_return
 # Independent initializations at the starts of each cohort; 1981 flexible and matched full-year starts.
 for gate in ['member','traded']:
  act=A if gate=='member' else np.ones_like(A)
  for year in [1981,1999,2011,2019]:
   first=dates.searchsorted(f'{year}-01-01');D=len(dates)-first;dd=dates[first:];yy=dd.year.to_numpy()
   for vol,corr,rules in [(1,3,rules1),(2,2,rules2)]:
    K=len(rules);ctx=lib.create(N,K);fq=np.array([x[1] for x in rules],np.int32);th=np.array([x[2] for x in rules],np.float64);pe=np.array([x[3] for x in rules],np.int32);ctl=np.array([x[4] for x in rules],np.int32);target=np.array([x[5] for x in rules],np.int32);su=np.empty((K,58),np.int32);out=np.empty((K,D,20));local=np.arange(N,dtype=np.int32);prev=np.full((K,58),-1,np.int32);Q=np.eye(N);ok=np.zeros(N,np.uint8)
    for d in range(first,len(dates)):
     # Only monthly evaluations update signal. Current membership changes still handled daily.
     if flags[d]&4:
      mat={}
      for y in {vol,corr}:
       x=r[starts[y][d]:d];good=np.isfinite(x).all(0);z=np.where(np.isfinite(x),x,0);z-=z.mean(0);cv=z.T@z*252/(len(z)-1);mat[y]=(cv,good)
      V,ov=mat[vol];C,oc=mat[corr];vv=V.diagonal();cc=C.diagonal();ok=np.ascontiguousarray(ov&oc&(vv>1e-14)&(cc>1e-14)&(act[d]>0),np.uint8);scale=np.sqrt(np.maximum(vv,0)/np.maximum(cc,1e-14));Q=np.ascontiguousarray(C*scale[:,None]*scale[None,:])
     # If portfolio becomes empty unexpectedly, engine initializes from last scheduled estimate; gate current membership.
     oknow=np.ascontiguousarray(ok&(act[d]>0),np.uint8);buf=np.empty((K,20));lib.step(ctx,N,Q,local,oknow,F[d],G[d],G[d-1],act[d],int(flags[d]),fq,th,pe,ctl,target,buf,su);out[:,d-first]=buf
     ss=np.sort(su,axis=1);changed=np.flatnonzero(np.any(ss!=prev,axis=1))
     for j in changed:
      assert all(act[d,k] for k in ss[j] if k>=0)
      events.append((gate,year,rules[j][0],dates[d].date(),' '.join(syms[k] for k in ss[j] if k>=0)))
     prev=ss
    lib.destroy(ctx);assert np.isfinite(out).all() and (out[:,:,0]>0).all()
    for j,rule in enumerate(rules):
     q=out[j];label=f'{gate}|{year}|{rule[0]}';paths[label]=q
     for k in su[j]:
      if k>=0:endhold.append((gate,year,rule[0],syms[k]))
     for bps in COST:
      ret=q[:,0]*(1-bps/10000*q[:,1])*(1-bps/10000*q[:,2])-1;turn=q[:,1]+q[:,2]
      for lo,hi in [(year,2025),(2026,2026)]+[(y,y) for y in range(year,2026)]:
       mask=(yy>=lo)&(yy<=hi);x=ret[mask];ex=x-rf[first:][mask];w=np.cumprod(np.r_[1.,1+x]);n=hi-lo+1;z=q[mask]
       summary.append(dict(strategy=label,universe=gate,start=year,rule=rule[0],cost_bps=bps,period=f'{lo}-{hi}',years=n,total_return=w[-1]-1,cagr=w[-1]**(1/n)-1 if hi<2026 else np.nan,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(w/np.maximum.accumulate(w)-1).min(),annual_oneway_turnover=turn[mask].sum()/(2*n),mean_holdings=z[:,3].mean(),min_holdings=z[:,3].min(),mean_target=z[:,19].mean(),min_target=z[:,19].min(),below_target_days=int((z[:,19]<rule[5]).sum()) if rule[4]!=2 else np.nan,discretionary_swaps=int(z[:,12].sum()),mandatory_fills=int(z[:,13].sum()),reset_events=int(z[:,7].sum()),forced_exits=int(z[:,10].sum()),forced_exit_no_quote=int(z[:,11].sum()),untradeable_events=int((z[:,8]>0).sum()),frozen_events=int((z[:,9]>0).sum()),mean_cash=z[:,4].mean()))
    print(gate,year,vol,corr,'done',flush=True)
 pd.DataFrame(summary).to_csv(o/'summary.csv',index=False);pd.DataFrame(endhold,columns=['universe','start','rule','ticker']).to_csv(o/'latest_targets.csv',index=False);pd.DataFrame(events,columns=['universe','start','rule','date','tickers']).to_csv(o/'target_events.csv.gz',index=False,compression='gzip')
 for year in [1981,1999,2011,2019]:
  labels=[k for k in paths if int(k.split('|')[1])==year];np.savez_compressed(o/f'paths_{year}.npz',strategies=np.array(labels),dates=dates[dates.year>=year].strftime('%Y-%m-%d').to_numpy(dtype='U10'),paths=np.array([paths[k] for k in labels]),fields=np.array(['gross_factor','forced_turn','voluntary_turn','holdings','cash','stale','assessment','reset','missing','frozen','forced_exit','exit_no_quote','swaps','fills','eligibility_kicks','persistence_pending','threshold_rejected','predicted_variance_reduction','cap_hit','selected_count']))
 # Identical calendar time slices of prior full-universe paths (1930s no; historical strategies started 1981).
 refs=[]
 for file,labels in [('1y_3y_paths.npz',['1y/3y|adaptive_M_0.25pct_p3','1y/3y|calendar_A','1y/3y|calendar_M']),('2y_2y_paths.npz',['2y/2y|calendar_A'])]:
  zz=np.load(P(a.prior)/file);ds=pd.DatetimeIndex(zz['dates']);rr=rf[dates.get_indexer(ds)]
  for label in labels:
   k=np.flatnonzero(zz['strategies']==label)[0];q=zz['paths'][k]
   for year in [1981,1999,2011,2019]:
    for bps in COST:
     net=q[:,0]*(1-bps/10000*q[:,1])*(1-bps/10000*q[:,2])-1
     for lo,hi in [(year,2025),(2026,2026)]:
      mask=(ds.year>=lo)&(ds.year<=hi);x=net[mask];ex=x-rr[mask];w=np.cumprod(np.r_[1.,1+x]);n=hi-lo+1
      refs.append(dict(strategy=label,start=year,cost_bps=bps,period=f'{lo}-{hi}',cagr=w[-1]**(1/n)-1 if hi<2026 else np.nan,total_return=w[-1]-1,daily_vol=x.std(ddof=1)*np.sqrt(252),daily_excess_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),daily_max_drawdown=(w/np.maximum.accumulate(w)-1).min(),annual_oneway_turnover=(q[mask,1]+q[mask,2]).sum()/(2*n)))
 pd.DataFrame(refs).to_csv(o/'full_universe_comparison.csv',index=False)
 caprows=[]
 for year in [1981,1999,2011,2019]:
  x=cap.reindex(range(year,2026));assert x.notna().all();caprows.append(dict(start=year,period=f'{year}-2025',total_return=np.prod(1+x)-1,cagr=np.prod(1+x)**(1/len(x))-1))
 pd.DataFrame(caprows).to_csv(o/'cap_benchmark.csv',index=False)
 (o/'manifest.json').write_text(json.dumps(dict(dataset=manifest,ods_sha256=h(a.ods),tickers=syms.tolist(),start_years=[1981,1999,2011,2019],costs=COST,latest=str(dates[-1].date())),indent=2))
if __name__=='__main__':main()

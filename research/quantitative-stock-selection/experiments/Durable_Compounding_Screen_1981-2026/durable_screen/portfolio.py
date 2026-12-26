from screen import *
import faulthandler;faulthandler.enable()
import ctypes as ct,subprocess
from itertools import product
D,rf,names,px,A,r=load('SP');N=len(names);first=D.searchsorted('1981');dd=D[first:];Y=dd.year.to_numpy()
scores_=pd.read_parquet(O/'SP_stock_year.parquet').set_index(['year','ticker']);names=np.array(names)
rules=['unrestricted','history5','history7','history10']+[f'{l}y_{t:g}' for l,t in product(L,T)]+[f'{name}_{t:g}' for name,t in product(['AND','OR','recent_nonnegative'],T)]
K=len(rules);good=np.ascontiguousarray(np.isfinite(px),dtype=np.uint8);active=np.ascontiguousarray(A,dtype=np.uint8);fac=np.ones_like(px);last=np.full(N,np.nan)
for d in range(len(D)):
 v=good[d].astype(bool);obs=v&np.isfinite(last);fac[d,obs]=px[d,obs]/last[obs];last[v]=px[d,v]
subprocess.run(['g++','-O3','-shared','-fPIC','-Wl,-Bsymbolic',str(P/'engine.cpp'),'-o',str(P/'engine.so')],check=True)
lib=ct.CDLL(str(P/'engine.so'));dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
lib.create.argtypes=[ct.c_int,ct.c_int];lib.create.restype=ct.c_void_p;lib.destroy.argtypes=[ct.c_void_p];lib.step.argtypes=[ct.c_void_p,ct.c_int,dp,ip,bp,dp,bp,bp,bp,ct.c_int,ip,dp,ip,ip,dp,ip];lib.batch_daily.argtypes=[ct.POINTER(ct.c_void_p),ct.c_int,dp,bp,bp,bp,dp,ip]
contexts=(ct.c_void_p*K)(*[lib.create(N,1) for _ in rules]);freq=np.array([32],np.int32);th=np.array([0.]);pers=np.array([1],np.int32);ctl=np.array([1],np.int32)
path=np.empty((len(dd),K,20));sup=np.empty((K,50),np.int32);hold=[];elig=[]
for d in range(first,len(D)):
 year=D[d].year;buf=path[d-first]
 if d==first or D[d-1].year!=year:
  lo=D.searchsorted(f'{year-2}-01-01');mem=np.flatnonzero(A[d]);x=r[lo:d][:,mem];valid=np.isfinite(x).all(0)&(np.nan_to_num(x).std(0)>1e-7);ids=mem[valid].astype(np.int32);Q=np.ascontiguousarray(np.cov(x[:,valid],rowvar=False)*252);s=scores_.loc[year].reindex(names[ids])
  for k,rule in enumerate(rules):
   if rule=='unrestricted':ok=np.ones(len(ids),bool)
   elif rule.startswith('history'):ok=s[f'sharpe{rule[7:]}'].notna().to_numpy()
   else:
    tag,cut=rule.rsplit('_',1);t=float(cut)
    if tag.endswith('y'):ok=s[f'sharpe{tag[:-1]}'].ge(t).to_numpy()
    else:
     hist=s[['sharpe5','sharpe7','sharpe10']].notna().all(axis=1).to_numpy();a=s.sharpe5.ge(t).to_numpy();b=s.sharpe10.ge(t).to_numpy();ok=hist&({'AND':a&b,'OR':a|b,'recent_nonnegative':b&s.sharpe5.ge(0).to_numpy()}[tag])
   lib.step(contexts[k],len(ids),Q,ids,np.ascontiguousarray(ok,dtype=np.uint8),fac[d],good[d],good[d-1],active[d],32,freq,th,pers,ctl,buf[k],sup[k]);selected=sup[k][sup[k]>=0];assert len(selected)==min(50,ok.sum()) and len(np.unique(selected))==len(selected) and set(selected).issubset(set(ids[ok]));elig.append((rule,year,len(mem),len(ids),int(ok.sum()),len(selected)))
   for j in selected:hold.append((rule,year,names[j],1/len(selected)))
  if year%5==0:print('portfolio',year,flush=True)
 else:lib.batch_daily(contexts,K,fac[d],good[d],good[d-1],active[d],buf,sup)
for ctx in contexts:lib.destroy(ctx)
pd.DataFrame(hold,columns=['rule','year','ticker','target_weight']).to_csv(O/'portfolio_holdings.csv',index=False);pd.DataFrame(elig,columns=['rule','year','members','eligible2','screen_pass','selected']).to_csv(O/'portfolio_eligibility.csv',index=False)
np.savez_compressed(O/'portfolio_paths.npz',dates=dd.to_numpy(),rules=rules,paths=path,fields=['gross_factor','exit_turn','trade_turn','holdings','cash','stale','assessment','reset','missing','frozen','forced_exit','exit_no_quote','swaps','fills','eligibility_kicks','persistence_pending','threshold_rejected','predicted_relative_variance_reduction','swap_cap_hit','selected_count'])
periods=[('full',1981,2025),('development',1981,2005),('validation',2006,2025),('2026_YTD',2026,2026)]+[(str(y),y,min(y+9,2025)) for y in [1990,2000,2010,2020]]+[('1980s',1981,1989)]
results=[];ann=[]
for k,rule in enumerate(rules):
 p=path[:,k];turn=p[:,1]+p[:,2]
 for c in [0,1,5,10,25,50]:
  x=p[:,0]*(1-c/10000*p[:,1])*(1-c/10000*p[:,2])-1
  for y in range(1981,2027):
   m=Y==y;ann.append((rule,c,y,np.prod(1+x[m])-1,turn[m].sum()/2,p[m,3].mean()))
  for lab,lo,hi in periods:
   m=(Y>=lo)&(Y<=hi);z=x[m];e=z-rf[first:][m];w=np.cumprod(np.r_[1.,1+z]);n=hi-lo+1
   results.append((rule,c,lab,w[-1]-1,w[-1]**(1/n)-1 if hi<2026 else np.nan,z.std(ddof=1)*np.sqrt(252),e.mean()/e.std(ddof=1)*np.sqrt(252),e.mean()/np.sqrt(np.mean(np.minimum(e,0)**2))*np.sqrt(252),(w/np.maximum.accumulate(w)-1).min(),turn[m].sum()/2/n,p[m,3].mean(),p[m,3].min(),p[m,4].mean(),p[m,10].sum(),p[m,11].sum()))
s=pd.DataFrame(results,columns=['rule','cost_bps','period','total_return','cagr','vol','sharpe','sortino','drawdown','turnover','mean_holdings','min_holdings','cash','forced_exits','unquoted_exits']);s.to_csv(O/'portfolio_summary.csv',index=False);pd.DataFrame(ann,columns=['rule','cost_bps','year','return','turnover','mean_holdings']).to_csv(O/'portfolio_annual.csv',index=False)
old=pd.read_csv(I/'original_control.csv');a=s.query('rule=="unrestricted" and period=="full"').merge(old.query('period=="1981-2025"'),on='cost_bps',suffixes=('_now','_old'));audit={k:float((a[x]-a[y]).abs().max()) for k,x,y in [('CAGR','cagr_now','cagr_old'),('vol','vol','daily_vol'),('Sharpe','sharpe','daily_excess_sharpe'),('drawdown','drawdown','daily_max_drawdown')]};assert max(audit.values())<1e-10,audit
(O/'portfolio_audit.json').write_text(json.dumps({'baseline_max_abs_difference':audit,'rules':len(rules),'selection_count_audit':'passed'},indent=2));print('portfolio complete',audit,flush=True)

"""Matched-cohort predictive evaluation; no selection of horizons on historical performance."""
from experiment import *
import itertools
def holm(p):
 p=np.asarray(p);o=np.argsort(p);a=np.empty(len(p));a[o]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[o]));return a
def paired(d):
 z=d.groupby((d.index-2011)//3).mean().to_numpy();obs=z.mean()
 if len(z)<4:return np.nan
 null=np.array([np.mean(z*np.array(sign)) for sign in itertools.product([-1,1],repeat=len(z))])
 return np.mean(abs(null)>=abs(obs)-1e-14)
def cols(k,sign):
 base={'beta':'base252_beta','corr':'base252_corr','cov':'base252_cov','exposure':'base252_beta','lag_beta':'base21_lag_beta','peak_time':'base21_peak_time','drawdown':'base252_vol','post_return':'base252_beta','recovery_days':'base252_beta'}[k]
 return base
def compare(F):
 output=[]; shifts=[]; asymmetric=[]; polarity=[]
 # evaluation time is event start; rows explicitly sorted by event alarm and prior history embargo.
 for eid,f in F.groupby('event_id',sort=False):
  a=f.iloc[0];meta=dict(event_id=eid,scope=a.scope,direction=a.direction,year=a.year,start=a.start,end=a.end)
  arrays={c:f[c].to_numpy() for c in f.columns if c in METRICS or c.startswith(('base','quiet','conditional','h','n1_','n3_','n5_','n10_','opposite')) or c in ['up_beta','down_beta','loo_breadth_mag_pass']}
  loo=arrays['loo_breadth_mag_pass']
  def pair(b,h,y,mask):
   if mask.sum()<10:return (np.nan,np.nan)
   bb=b[mask];hh=h[mask];yy=y[mask]
   return ic(bb,yy),ic((rankdata(bb)+rankdata(hh))/2,yy)
  for k in METRICS:
   if k=='recovery_days' and a.direction>0:continue
   base=cols(k,a.direction);sign=-1 if k=='drawdown' else 1
   b=sign*arrays[base];y=arrays[k]
   for years in [1,3,5,10]:
    h=arrays[f'h{years}_{k}'];scored=np.isfinite(b)&np.isfinite(h);m=scored&np.isfinite(y)
    if m.sum()<10:continue
    B=b[m];H=h[m];Y=y[m]
    combo=(rankdata(B)+rankdata(H))/2
    row=dict(**meta,metric=k,history_years=years,scored=int(scored.sum()),observed=int(m.sum()),history=ic(H,Y),baseline=ic(B,Y),combined=ic(combo,Y),mean_history_n=arrays[f'n{years}_{k}'][m].mean(),loo_baseline=np.nan,loo_combined=np.nan)
    row['loo_baseline'],row['loo_combined']=pair(b,h,y,m&loo)
    # Alternative ordinary horizons are compared against the fixed five-year historical window.
    if k in PRIMARY and years==5:
     bkey='beta' if k=='exposure' else k
     for w in WINDOWS:
      col=f'base{w}_{bkey}'
      if col in arrays:
       bb=arrays[col];v=m&np.isfinite(bb);row[f'base{w}_ic'],row[f'combined_vs{w}_ic']=pair(bb,h,y,v);row[f'base{w}_n']=int(v.sum())
     bb=arrays['quiet_'+bkey];v=m&np.isfinite(bb);row['quiet_ic'],row['quiet_combo_ic']=pair(bb,h,y,v);row['quiet_n']=int(v.sum())
     if k in ['beta','exposure']:
      bb=arrays['conditional_down' if a.direction<0 else 'conditional_up'];v=m&np.isfinite(bb);row['conditional_ic'],row['conditional_combo_ic']=pair(bb,h,y,v);row['conditional_n']=int(v.sum())
    output.append(row)
   if k in PRIMARY or k=='lag_beta':
    m=np.isfinite(y)&np.isfinite(b)
    if m.any():shifts.append(dict(**meta,metric=k,n=int(m.sum()),median_event=np.median(y[m]),median_base=np.median(b[m]),median_difference=np.median(y[m]-b[m]),rank_stability=ic(y[m],b[m])))
  for k in ['beta','exposure']:
   h=arrays[f'h5_{k}'];o=arrays[f'opposite5_{k}'];b=arrays['base252_beta'];y=arrays[k]
   m=np.isfinite(h)&np.isfinite(o)&np.isfinite(b)&np.isfinite(y)
   if m.sum()>=10:
    B=b[m];H=h[m];Y=y[m];Q=o[m]
    polarity.append(dict(**meta,metric=k,n=int(m.sum()),same=ic(H,Y),opposite=ic(Q,Y),ordinary=ic(B,Y),same_combo=ic((rankdata(B)+rankdata(H))/2,Y),opposite_combo=ic((rankdata(B)+rankdata(Q))/2,Y)))
  u=arrays['up_beta'];d=arrays['down_beta'];bu=arrays['conditional_up'];bd=arrays['conditional_down'];m=np.isfinite(u)&np.isfinite(d)&np.isfinite(bu)&np.isfinite(bd)
  if m.sum()>=10:asymmetric.append(dict(**meta,n=int(m.sum()),median_event_asymmetry=np.median(u[m]-d[m]),median_prior_asymmetry=np.median(bu[m]-bd[m]),asymmetry_ic=ic(bu[m]-bd[m],u[m]-d[m])))
  if len(shifts)%500<5: print('evaluating event',eid,flush=True)
 pd.DataFrame(polarity).to_csv(O/'polarity_events.csv',index=False)
 P=pd.DataFrame(output);P.to_csv(O/'prediction_events.csv',index=False)
 pd.DataFrame(shifts).to_csv(O/'event_shifts.csv',index=False);pd.DataFrame(asymmetric).to_csv(O/'asymmetry_events.csv',index=False)
 # Event weight equal within year; year weight equal across the reused evaluation years.
 # Each comparison is paired on valid IC rows, including matched baseline vs same combo.
 P=P[(P.year>=2011)&(P.year<=2025)]
 cols2=['history','baseline','combined','loo_baseline','loo_combined','base21_ic','combined_vs21_ic','base63_ic','combined_vs63_ic','base252_ic','combined_vs252_ic','base756_ic','combined_vs756_ic','base1260_ic','combined_vs1260_ic','quiet_ic','quiet_combo_ic','conditional_ic','conditional_combo_ic']
 result=[]
 for key,g in P.groupby(['scope','direction','metric','history_years']):
  row=dict(zip(['scope','direction','metric','history_years'],key));g=g.dropna(subset=['baseline','combined','history'])
  if len(g)==0:continue
  row.update(events=len(g),years=g.year.nunique(),mean_observed=g.observed.mean(),mean_history_n=g.mean_history_n.mean())
  for c in cols2:
   if c in g:row[c]=g.groupby('year')[c].mean().mean()
  row['lift']=row['combined']-row['baseline'];result.append(row)
 S=pd.DataFrame(result);S.to_csv(O/'prediction_summary.csv',index=False)
 primary=[]
 for key,g in P[(P.scope=='market')&(P.history_years==5)&P.metric.isin(PRIMARY)].groupby(['direction','metric']):
  g=g.dropna(subset=['baseline','combined','history']);d=g.assign(delta=g.combined-g.baseline).groupby('year').delta.mean()
  if len(d):primary.append(dict(direction=key[0],metric=key[1],years=len(d),events=len(g),lift=d.mean(),nominal_p=paired(d)))
 p=pd.DataFrame(primary);p['holm_p']=holm(p.nominal_p.fillna(1));p.to_csv(O/'primary_paired.csv',index=False)
 print('PRIMARY\n',S[(S.scope=='market')&(S.history_years==5)&S.metric.isin(PRIMARY)][['direction','metric','events','history','baseline','combined','lift','quiet_ic','conditional_ic']].to_string(index=False))
 print('PAIRED\n',p.to_string(index=False))
def examples(F):
 names=['MSFT','AZO','ORLY','WMT','TJX','ROST','CALM','RGLD','FNV','ROL','SNPS','CDNS','HEI','TDG','TPL','LLY','NVO','LIN','JNJ','PG']
 z=F[(F.scope=='market')&(F.year<=2025)&F.ticker.isin(names)]
 z.groupby(['ticker','direction']).agg(events=('beta','count'),mean_beta=('beta','mean'),mean_corr=('corr','mean'),mean_cov=('cov','mean'),median_exposure=('exposure','median'),positive_fraction=('stock_return',lambda x:(x.dropna()>0).mean()),median_return=('stock_return','median'),median_post_return=('post_return','median'),median_recovery_days=('recovery_days','median')).to_csv(O/'candidate_fingerprints.csv')
if __name__=='__main__':
 f=pd.read_parquet(O/'causal_fingerprints.parquet');compare(f);examples(f)

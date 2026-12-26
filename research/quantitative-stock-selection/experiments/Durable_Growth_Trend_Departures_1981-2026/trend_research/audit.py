from common import *
def audit():
 verify();report={}
 for u in ['SP','World']:
  D,n,p,A=load(u);x=pd.read_parquet(I/f'{u}_stock_year.parquet'); ix={t:i for i,t in enumerate(n)};err=[];checks=0;counts={}
  for h in [1,3,5,10]:
   g=x[x.year+h<=2026];counts[str(h)]={'reported_rows':len(g),'available_proxy':int(g[f'f{h}'].notna().sum()),'missing_endpoint':int(g[f'uncertain{h}'].sum()),'membership_exit':int(g[f'exit{h}'].sum())}
   for y,t in g.sample(min(500,len(g)),random_state=h)[['year','ticker']].itertuples(index=False,name=None):
    a=D.searchsorted(f'{y}-01-01');b=D.searchsorted(f'{y+h}-01-01');z=p[a:b,ix[t]]
    expected=(z[np.flatnonzero(np.isfinite(z))[-1]]/z[0])**(1/h)-1 if len(z) and np.isfinite(z[0]) else np.nan
    actual=g.loc[(g.year==y)&(g.ticker==t),f'f{h}'].iloc[0];assert np.isfinite(actual)==np.isfinite(expected)
    if np.isfinite(expected):err.append(abs(actual-expected))
    checks+=1
  report[u]={'sampled_forward_recomputations':checks,'max_absolute_error':max(err),'columns':len(n),'date_start':str(D[0]),'date_end':str(D[-1]),'counts':counts}
 (O/'audit.json').write_text(json.dumps(report,indent=2));(I/'all_input_hashes.json').write_text(json.dumps({p.name:sha(p) for p in I.iterdir() if p.is_file() and p.name!='all_input_hashes.json'},indent=2))
if __name__=='__main__':audit()

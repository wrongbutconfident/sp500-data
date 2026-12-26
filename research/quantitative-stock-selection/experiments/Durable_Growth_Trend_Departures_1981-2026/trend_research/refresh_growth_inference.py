from common import *
for u in ['SP','World']:
 s=pd.read_csv(O/f'{u}_growth_summary.csv');f=pd.read_parquet(O/f'{u}_growth_forward.parquet')
 for i,z in s.iterrows():
  g=f[(f.common==z.common)&(f.rule==z.rule)&(f.horizon==z.horizon)&(f['mode']==z['mode'])]
  if z.split=='dev':g=g[g.year+g.horizon-1<=2005]
  if z.split=='val':g=g[g.year>=2006]
  if len(g)>=max(8,2*max(3,z.horizon)):continue
  s.loc[i,['lo','hi','p']]=np.nan
 for k,g in s.groupby(['split','common','mode']):s.loc[g.index,'BY']=by(g.p)
 s.to_csv(O/f'{u}_growth_summary.csv',index=False)

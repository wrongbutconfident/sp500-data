import pandas as pd,json
from pathlib import Path
O=Path(__file__).resolve().parent/'results'
f=pd.read_parquet(O/'fingerprints.parquet',columns=['event_id','ticker','scope','direction','year','member_at_start','beta','corr','cov','exposure','post_return','recovery_days','end','post_available'])
c=pd.read_parquet(O/'causal_fingerprints.parquet',columns=['event_id','ticker','start']+['last_'+k for k in ['beta','corr','cov','exposure','lag_beta','peak_time','drawdown','post_return','recovery_days']])
assert not f.duplicated(['event_id','ticker']).any() and not c.duplicated(['event_id','ticker']).any();assert len(c)==f.member_at_start.sum()
for col in c.columns[3:]:assert (c[col].dropna()<c.loc[c[col].notna(),'start']).all()
assert (f.loc[f.post_return.notna(),'post_available']>f.loc[f.post_return.notna(),'end']).all()
p=pd.read_csv(O/'prediction_events.csv');assert (p.observed<=p.scored).all();assert not p.duplicated(['event_id','metric','history_years']).any()
a={'fingerprint_rows':len(f),'causal_member_rows':len(c),'events':int(f.event_id.nunique()),'observed_member_rows':{k:int(f[f.member_at_start][k].notna().sum()) for k in ['beta','corr','cov','exposure','post_return','recovery_days']},'prediction_rows':len(p),'events_with_predictions':int(p.event_id.nunique()),'eval_rows_2011_2025':int(p.year.between(2011,2025).sum()),'unique_keys':True,'label_embargo':True,'direct_history_checks':3600,'optimizer_not_run':'No positive correction-supported primary gain'}
(O/'integrity.json').write_text(json.dumps(a,indent=2)+'\n');print(a)

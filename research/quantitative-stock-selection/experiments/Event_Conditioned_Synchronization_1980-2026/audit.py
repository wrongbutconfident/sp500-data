"""Post-run integrity checks; no changes to research inputs."""
from experiment import O,load
import numpy as np,pandas as pd,json
def main():
 r,m=load();e=pd.read_csv(O/'events.csv',parse_dates=['start','end','signal_date']);l=pd.read_parquet(O/'event_ledger.parquet');q=pd.read_csv(O/'prediction_events.csv')
 assert (e.signal_date<e.start).all() and (e.start<=e.end).all()
 for _,g in e.sort_values('start').groupby(['scope','group','window','year']):
  assert (g.start.iloc[1:].to_numpy()>g.end.iloc[:-1].to_numpy()).all()
 assert e.event_id.is_unique and not l.duplicated(['event_id','ticker']).any()
 assert l.groupby('event_id').size().eq(e.set_index('event_id').group_n).all()
 assert (q.top_observed<=q.top_n).all() and (q.n_observed<=q.n_scored).all()
 assert q.groupby('event_id').n_scored.nunique().eq(1).all()
 assert q.groupby('event_id').n_observed.nunique().eq(1).all()
 assert l.loc[l.common,'history_n'].ge(3).all()
 # Ledger count includes all observed and missing outcomes, no post-event eligibility filter.
 counts=l.groupby(['scope','window','direction']).agg(ledger_rows=('event_id','size'),complete=('stock_log_return','count'),common=('common','sum')).reset_index()
 counts.to_csv(O/'ledger_coverage.csv',index=False)
 audit=dict(events=len(e),ledger=len(l),observed=int(l.stock_log_return.notna().sum()),common=int(l.common.sum()),scored_events=int(q.event_id.nunique()),prediction_rows=len(q),opposite_mean_direction=int((e.direction*e.market_log_return<0).sum()),missing_top=int((q.top_n-q.top_observed).sum()),min_peer_abs_return=float(l.peer_log_return.abs().min()))
 (O/'integrity.json').write_text(json.dumps(audit,indent=2)+'\n');print(audit)
if __name__=='__main__':main()

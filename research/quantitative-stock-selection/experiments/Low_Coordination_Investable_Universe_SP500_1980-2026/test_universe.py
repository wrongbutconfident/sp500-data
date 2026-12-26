"""Independent integrity checks of the generated interval history."""
from pathlib import Path
import sys, pandas as pd, numpy as np
p=Path(sys.argv[1] if len(sys.argv)>1 else 'universe/results')
src=Path(sys.argv[2] if len(sys.argv)>2 else 'coord')
i=pd.read_csv(p/'eligibility_intervals.csv',parse_dates=['qualified_on','eligible_start','eligible_end_inclusive','membership_start','membership_end_exclusive'])
q=pd.read_csv(p/'qualification_events.csv',parse_dates=['end','eligible_from_next_session'])
d=pd.read_csv(p/'daily_counts.csv',parse_dates=['date'])
m=pd.read_parquet(src/'inputs/membership.parquet')
e=pd.read_csv(src/'results/events.csv')
assert (q.event_correlation<=.25).all() and q.low_relative.all() and q.member_at_close.all()
assert q.groupby('ticker').first_observation.sum().eq(1).all()
assert (q.eligible_from_next_session.dropna()>q.loc[q.eligible_from_next_session.notna(),'end']).all()
assert (i.eligible_start>i.qualified_on).all()
first=q.groupby('ticker').end.min()
assert i.qualified_on.eq(i.ticker.map(first)).all()
for t,g in i.groupby('ticker'):
 g=g.sort_values('eligible_start')
 assert (g.eligible_start.iloc[1:].to_numpy()>g.eligible_end_inclusive.iloc[:-1].to_numpy()).all()
# independently reconstruct subset membership on every 31st session and final session.
for r in d.iloc[list(range(0,len(d),31))+[len(d)-1]].itertuples():
 roster=set(m.loc[(m.start<=r.date)&(m.end.isna()|(m.end>r.date)),'ticker'])
 qualifying=set(first[first<r.date].index)&roster
 got=set(i.loc[(i.eligible_start<=r.date)&(i.eligible_end_inclusive>=r.date),'ticker'])
 assert got==qualifying and len(got)==r.eligible_count
print('PASS: threshold, event evidence, earliest eligibility, no overlapping ticker intervals, and independently reconstructed roster/qualification on sampled sessions.')

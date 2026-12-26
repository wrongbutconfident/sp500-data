"""Causal cumulative eligible universe, using existing event/stock and membership ledgers."""
from pathlib import Path
import argparse,hashlib,json
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
# fixed specification; no threshold tuning
EXPECTED={'events': 'c0993e431310e5ddf6b94faaebc723d8efebf56425d21893a754917289e45d76', 'ledger': 'f752ade303e9a63810a497b82d523e5423100fd98fc9d2ed8a7121f887dce3c7', 'membership': '24b0c3f6aaf82765e58d7567ac596a2dc1a1170331b3ec38ec512908a116d241', 'returns': '671ec1ea684b170a5ce4f9358b2b27e7b4d59eebb3d0dd8f0b93863925ec2db4'}
HORIZON=21; QUANTILE=.20; MAX_CORR=.25; CUTOFF=pd.Timestamp('2026-12-22')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(source,out):
 out.mkdir(parents=True,exist_ok=True)
 files={'events':source/'results/events.csv','ledger':source/'results/event_ledger.parquet','membership':source/'inputs/membership.parquet','returns':source/'inputs/sp500_returns.parquet'}
 for k,p in files.items():
  if sha(p)!=EXPECTED[k]:raise ValueError(f'Source hash mismatch: {k}')
 e=pd.read_csv(files['events'],parse_dates=['start','end']);m=pd.read_parquet(files['membership']);cal=pd.read_parquet(files['returns'],columns=[]).index.as_unit('ns')
 e=e[(e.scope=='market')&(e.window==HORIZON)&(e.end<=CUTOFF)].copy()
 l=pd.read_parquet(files['ledger'],columns=['event_id','ticker','stock_log_return','peer_log_return','event_correlation','loo_breadth_mag_pass'])
 l=l[l.event_id.isin(e.event_id)].merge(e[['event_id','start','end','direction','breadth','pairwise_corr','market_log_return']],on='event_id',validate='many_to_one')
 # Every candidate must have observed the complete window, defined correlation, and
 # membership at the alarm close. Ranking uses only information known at that close.
 def active(d):return set(m.loc[(m.start<=d)&(m.end.isna()|(m.end>d)),'ticker'])
 chunks=[]
 for eid,g in l.groupby('event_id'):
  d=g.end.iloc[0];g=g.copy()
  g['member_at_close']=g.ticker.isin(active(d))
  g['observed']=g.stock_log_return.notna()&g.event_correlation.notna()&g.member_at_close
  x=g.loc[g.observed].sort_values(['event_correlation','ticker'])
  k=int(np.ceil(QUANTILE*len(x)))
  g['corr_rank_pct']=np.nan
  if len(x):g.loc[x.index,'corr_rank_pct']=np.arange(1,len(x)+1)/len(x)
  g['low_relative']=g.index.isin(x.head(k).index)
  g['qualifies']=g.low_relative & (g.event_correlation<=MAX_CORR)
  g['positive_return']=g.stock_log_return.gt(0)&g.stock_log_return.notna()
  g['directional_resistance']=(-g.direction*(g.stock_log_return-g.peer_log_return))>0
  # Diagnostic flags, not gates, to avoid mixing upside lag with resilience.
  chunks.append(g)
 q=pd.concat(chunks,ignore_index=True)
 evidence=q[q.qualifies].sort_values(['end','ticker','event_id']).copy()
 evidence['first_observation']=~evidence.ticker.duplicated()
 first=evidence[evidence.first_observation].set_index('ticker').end
 def next_session(d): 
  i=cal.searchsorted(d,side='right')
  return cal[i] if i<len(cal) else pd.NaT
 evidence['eligible_from_next_session']=evidence.end.map(next_session)
 # Historical membership intervals; qualification never expires, reentry can occur only on membership restart.
 # Strict after event close, historical membership at each session. At an entry on index inclusion date,
 # execution convention is at that day's close or later (membership exact announcement time unknown).
 rows=[]
 for r in m.itertuples():
  if r.ticker not in first:continue
  cutoff=next_session(first[r.ticker]); 
  if pd.isna(cutoff):continue
  start=max(pd.Timestamp(r.start),cutoff)
  end=min(pd.Timestamp(r.end) if pd.notna(r.end) else CUTOFF+pd.Timedelta(days=1),CUTOFF+pd.Timedelta(days=1))
  lo=cal.searchsorted(start);hi=cal.searchsorted(end)
  if lo<hi:
   rows.append(dict(ticker=r.ticker,qualified_on=first[r.ticker],eligible_start=cal[lo],eligible_end_inclusive=cal[hi-1],membership_start=r.start,membership_end_exclusive=r.end))
 intervals=pd.DataFrame(rows).sort_values(['eligible_start','ticker'])
 days=cal[(cal>=e.start.min())&(cal<=CUTOFF)]
 counts=np.zeros(len(days)+1,int);members=np.zeros(len(days)+1,int)
 for r in intervals.itertuples():
  counts[days.searchsorted(r.eligible_start)]+=1;counts[days.searchsorted(r.eligible_end_inclusive,side='right')]-=1
 for r in m.itertuples():
  a=days.searchsorted(r.start);b=len(days) if pd.isna(r.end) else days.searchsorted(r.end)
  if a<b:members[a]+=1;members[b]-=1
 daily=pd.DataFrame({'date':days,'eligible_count':np.cumsum(counts[:-1]),'membership_count':np.cumsum(members[:-1])})
 assert (daily.eligible_count<=daily.membership_count).all()
 current=intervals[(intervals.eligible_start<=CUTOFF)&(intervals.eligible_end_inclusive>=CUTOFF)].copy()
 stats=evidence.groupby('ticker').agg(qualifying_events=('event_id','size'),lowest_event_corr=('event_correlation','min'),decline_qualifications=('direction',lambda s:(s==-1).sum()),rise_qualifications=('direction',lambda s:(s==1).sum()))
 downs=evidence[(evidence.direction==-1)&evidence.positive_return].groupby('ticker').size()
 stats['positive_decline_qualifications']=downs.reindex(stats.index).fillna(0).astype(int)
 current=current.merge(stats,left_on='ticker',right_index=True).sort_values('ticker')
 # latest list is not a selection ranking. Annual/as-of count table for research.
 annual=daily.assign(year=daily.date.dt.year).groupby('year').agg(first_session=('date','first'),first_eligible=('eligible_count','first'),last_session=('date','last'),last_eligible=('eligible_count','last'),last_members=('membership_count','last')).reset_index()
 events=q.groupby('event_id').agg(observed=('observed','sum'),qualifiers=('qualifies','sum')).merge(evidence.groupby('event_id').first_observation.sum().rename('new_qualifiers'),left_index=True,right_index=True,how='left').fillna(0).reset_index().merge(e,on='event_id')
 assert (intervals.eligible_start>intervals.qualified_on).all()
 assert (intervals.eligible_start>=intervals.membership_start).all()
 assert (intervals.membership_end_exclusive.isna()|(intervals.eligible_end_inclusive<intervals.membership_end_exclusive)).all()
 # Exact membership check at current as-of.
 assert set(current.ticker)<=active(CUTOFF)
 assert current.ticker.is_unique
 for name,df in [('qualification_events',evidence),('eligibility_intervals',intervals),('latest_universe',current),('daily_counts',daily),('annual_counts',annual),('event_counts',events)]:
  df.to_csv(out/(name+'.csv'),index=False)
 # complete row audit for all event roster members, allows review of threshold alternatives.
 q.to_parquet(out/'event_qualification_audit.parquet',index=False,compression='zstd')
 meta={'source_sha256':{k:sha(p) for k,p in files.items()},'window':HORIZON,'relative_quantile':QUANTILE,'absolute_corr_ceiling':MAX_CORR,'cutoff':str(CUTOFF.date()),'events':len(e),'qualifications':len(evidence),'unique_qualified':len(first),'intervals':len(intervals),'current_eligible':len(current),'current_members':len(active(CUTOFF)),'year_end_2025':int(annual.loc[annual.year==2025,'last_eligible'].iloc[0]),'first_qualification':str(first.min().date()),'checks':'membership, no same-day entry, no eligibility beyond membership interval, unique latest, daily subset bound'}
 (out/'audit.json').write_text(json.dumps(meta,indent=2)+'\n')
 print(json.dumps(meta,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'results');a=p.parse_args();build(a.source,a.out)

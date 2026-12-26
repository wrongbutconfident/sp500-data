from screen import *
d={}
for u in ['SP','World']:
 a=pd.read_parquet(O/f'{u}_stock_year.parquet');a=a[a.year<=2025];d[u]={'member_years':len(a),'distinct_tickers':a.ticker.nunique(),'eligible_by_lookback':{l:int(a[f'sharpe{l}'].notna().sum()) for l in L},'forward_coverage':{}}
 for h in H:
  g=a[(a.year+h<=2026)&a.sharpe10.notna()&a.sharpe5.notna()&a.sharpe7.notna()]
  d[u]['forward_coverage'][h]={'origin_observations':len(g),'has_start_quote':int(g.start_quote.sum()),'observed_proxy':int(g[f'f{h}'].notna().sum()),'no_endpoint_quote':int(g[f'uncertain{h}'].sum()),'membership_exit':int(g[f'exit{h}'].sum())}
 w=pd.read_csv(O/f'{u}_annual_screen.csv');q=w[w.method.eq('sharpe')][['year','cohort','rule','passed']];o=w[~w.method.eq('sharpe')].merge(q,on=['year','cohort','rule'],suffixes=('','_sharpe'));assert o.passed.eq(o.passed_sharpe).all()
 d[u]['matched_acceptance_counts']='passed'
(O/'screen_audit.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))

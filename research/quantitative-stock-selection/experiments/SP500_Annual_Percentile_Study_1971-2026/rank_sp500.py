"""Point-in-time annual security-return percentiles; no repository writes.
Usage: python rank_sp500.py --input input --output results
Requires duckdb, pandas, numpy, odfpy; dated wiki_*.csv optional.
"""
import argparse, pathlib, json, hashlib, re, math
import duckdb, pandas as pd, numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def normalize(s):
    return str(s).strip().upper().replace('.','-').replace('/','-')
def base(s):
    return re.sub(r'[-#]\d{5,6}(?:_CRSP)?$','',normalize(s))
def rank(d):
    d=d.copy(); d['rank']=d.groupby('year').annual_return.rank(method='average',ascending=False)
    d['n_ranked']=d.groupby('year').annual_return.transform('count')
    d['percentile']=100*(d.n_ranked-d['rank'])/(d.n_ranked-1)
    d['top_decile']=d.percentile>=90;d['bottom_decile']=d.percentile<=10
    d['above_median']=d.percentile>50;d['decade']=(d.year//10)*10
    return d
def summarize(d,keys):
    return d.groupby(keys,dropna=False).agg(observations=('percentile','count'),years=('year','nunique'),mean_percentile=('percentile','mean'),median_percentile=('percentile','median'),sd_percentile=('percentile','std'),top_decile_frequency=('top_decile','mean'),bottom_decile_frequency=('bottom_decile','mean'),above_median_frequency=('above_median','mean'),mean_return=('annual_return','mean'),median_return=('annual_return','median'),first_year=('year','min'),last_year=('year','max')).reset_index()
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='input');p.add_argument('--output',default='results');a=p.parse_args()
    i=pathlib.Path(a.input);o=pathlib.Path(a.output);o.mkdir(exist_ok=True,parents=True)
    c=duckdb.connect();c.execute('SET threads=4')
    c.execute('CREATE TABLE prices AS SELECT date::DATE AS date,ticker,adj_close,source FROM read_parquet(?)',[str(i/'prices.parquet')])
    c.execute('CREATE TABLE membership AS SELECT ticker,start::DATE AS start,"end"::DATE AS "end" FROM read_parquet(?)',[str(i/'membership_intervals.parquet')])
    duplicates=c.sql('SELECT ticker,date,count(*) n FROM prices GROUP BY ticker,date HAVING count(*)>1').df()
    duplicates.to_csv(o/'duplicate_price_keys.csv',index=False)
    assert duplicates.empty,'Duplicate price keys'
    c.execute('CREATE TABLE calendar AS SELECT date FROM prices GROUP BY date HAVING count(*)>=100')
    c.execute('CREATE TABLE years AS SELECT year(date) AS yr,min(date) first_day,max(date) last_day FROM calendar WHERE year(date) BETWEEN 1970 AND 2026 GROUP BY 1')
    c.execute('''CREATE TABLE cohort AS SELECT y.yr AS year,m.ticker,m.start AS membership_start,m."end" AS membership_end,y.first_day,y.last_day,p.last_day AS base_day,
        (SELECT max(date) FROM calendar WHERE date<=y.last_day AND (m."end" IS NULL OR date<m."end")) AS target_day
        FROM years y JOIN years p ON p.yr=y.yr-1 JOIN membership m ON m.start<=y.first_day AND (m."end" IS NULL OR m."end">y.first_day)
        WHERE y.yr BETWEEN 1971 AND 2026''')
    d=c.sql('''SELECT q.*, b.adj_close AS start_adj,b.source AS start_source,e.adj_close AS end_adj,e.source AS end_source 
        FROM cohort q LEFT JOIN prices b ON b.ticker=q.ticker AND b.date=q.base_day
        LEFT JOIN prices e ON e.ticker=q.ticker AND e.date=q.target_day''').df()
    assert not d.duplicated(['year','ticker']).any(),'Overlapping membership intervals'
    d['exit_during_year']=d.membership_end.notna() & (d.membership_end<=d.last_day)
    d['actual_end_day']=d.target_day
    d['status']='ok'
    d.loc[d.start_adj.isna() | (d.start_adj<=0),'status']='missing_or_nonpositive_start'
    d.loc[d.status.eq('ok') & (d.end_adj.isna() | (d.end_adj<0)),'status']='missing_or_negative_end'
    gaps=pd.read_csv(i/'exit_gaps.csv',parse_dates=['removed','next_trade','last_member_day'])
    for x in gaps.itertuples():
        ix=d.index[(d.ticker==x.ticker)&(d.membership_end==x.removed)&d.exit_during_year]
        for j in ix:
            if d.at[j,'status']!='ok':continue
            if x.next_trade<=d.at[j,'last_day'] and x.gap_days<=30:
                # Documented next-trade gap measured in raw price; multiply carried adjusted value.
                d.at[j,'end_adj']*=1+x.change
                d.at[j,'actual_end_day']=x.next_trade
                d.at[j,'status']='ok_exit_gap_next_trade_raw_ratio'
            else:d.at[j,'status']='unresolved_exit_gap'
    no=pd.read_csv(i/'no_trade_days.csv',parse_dates=['date'])
    nkeys=set(zip(no.ticker,no.date))
    d['start_carried']=[(t,b) in nkeys for t,b in zip(d.ticker,d.base_day)]
    d['end_carried']=[(t,b) in nkeys for t,b in zip(d.ticker,d.target_day)]
    d.loc[d.status.eq('ok') & d.start_carried,'status']='carried_start_untradeable'
    d.loc[d.status.eq('ok') & d.end_carried,'status']='carried_end_unresolved'
    # Recover a nearby actual last close on exits with missing/carried endpoint,
    # except known unresolved exit gaps. This is an exit-value proxy, not verified deal proceeds.
    need=d[(d.exit_during_year)&d.status.isin(['missing_or_negative_end','carried_end_unresolved'])][['year','ticker','base_day','target_day']]
    c.register('need',need)
    nearby=c.sql("""SELECT n.year,n.ticker,max(p.date) AS prior_trade,
                  arg_max(p.adj_close,p.date) AS prior_adj
                  FROM need n JOIN prices p ON p.ticker=n.ticker AND p.date<=n.target_day
                  AND p.date>=n.target_day-INTERVAL 7 DAY AND p.date>n.base_day
                  WHERE p.source!='carried-patch' AND p.adj_close>=0
                  GROUP BY n.year,n.ticker""").df()
    for v in nearby.itertuples():
        ix=d.index[(d.year==v.year)&(d.ticker==v.ticker)]
        for j in ix:
            if d.at[j,'start_adj']>0 and not d.at[j,'start_carried']:
                d.at[j,'end_adj']=v.prior_adj;d.at[j,'actual_end_day']=v.prior_trade
                d.at[j,'status']='ok_exit_last_trade_proxy'
    d['annual_return']=np.where(d.status.str.startswith('ok'),d.end_adj/d.start_adj-1,np.nan)
    d.loc[~np.isfinite(d.annual_return),'annual_return']=np.nan
    d.loc[(d.annual_return< -1),'status']='invalid_return'
    d.loc[d.status.eq('invalid_return'),'annual_return']=np.nan
    d['return_source']='upstream_adjusted_total_return'
    d['universe']='beginning_of_year'
    d['provisional']=d.year.eq(2026)
    d.to_csv(o/'historical_cohort_audit.csv',index=False)
    hist=rank(d[d.annual_return.notna() & (d.year<=2025)].copy())
    hist26=rank(d[d.annual_return.notna() & (d.year==2026)].copy())
    hist26.to_csv(o/'2026_upstream_start_cohort_sensitivity.csv',index=False)
    # Attached sheet uses decimal returns. Keep its reported universe and return basis separate.
    y=pd.read_excel(i/'S&P500 Return YTD 2026.ods',engine='odf')
    y=y.rename(columns={'Symbol':'ticker','Company Name':'reported_name','Return YTD':'annual_return'})
    y['annual_return']=pd.to_numeric(y.annual_return,errors='coerce'); y[y.annual_return.isna()].to_csv(o/'2026_missing_returns.csv',index=False); y=y.dropna(subset=['ticker','annual_return']).copy();y.ticker=y.ticker.astype(str).str.strip()
    assert y.ticker.is_unique and np.isfinite(y.annual_return).all()
    y['reported_ticker']=y.ticker;y['year']=2026;y['status']='ok_user_supplied'
    y['return_source']='user_supplied_unknown_dividend_basis';y['universe']='user_supplied_roster';y['provisional']=True
    m=c.sql('select * from membership').df()
    cutoff=pd.Timestamp('2026-12-21')
    active=m[(m.start<=cutoff)&(m['end'].isna()|(m['end']>cutoff))]
    active_map={k:list(g.ticker.unique()) for k,g in active.groupby(active.ticker.map(normalize))}
    start_map={k:list(g.ticker.unique()) for k,g in d[d.year==2026].groupby(d[d.year==2026].ticker.map(normalize))}
    def match(t):
        v=active_map.get(normalize(t),[])
        if len(v)==1:return v[0],'active_release_exact_normalized'
        v=start_map.get(normalize(t),[])
        if len(v)==1:return v[0],'start_cohort_exact_normalized'
        return 'YTD:'+t,'unmatched_user_identifier'
    y[['ticker','identity_status']]=pd.DataFrame([match(t) for t in y.ticker],index=y.index)
    assert y.ticker.is_unique
    y=rank(y);y.to_csv(o/'2026_supplied_rankings.csv',index=False)
    full=pd.concat([hist,y],ignore_index=True,sort=False)
    # Classifications: use contemporaneous archived Wikipedia snapshots, never today backfilled.
    wiki=[]
    for f in sorted(i.glob('wiki_*.csv')):
        z=pd.read_csv(f);wiki.append(z)
    w=pd.concat(wiki,ignore_index=True) if wiki else pd.DataFrame()
    alias={'META':'FB','ELV':'ANTM','GOOGL':'GOOG','PYPL':'PAYPAL','CTRA':'COG','BBWI':'LB','RVTY':'PKI','WBD':'DISCA','SBUX':'SBUX','FI':'FISV','XYZ':'SQ','GEHC':'GEHC','ETR':'ETR','SOLV':'SOLV'}
    # Don't apply mergers/spin-offs or GOOG/GOOGL aliases; only known rename pairs.
    alias={k:v for k,v in alias.items() if k in ['META','ELV','RVTY','FI','XYZ']}; alias.update({'GOOGL':'GOOG','BRK-B':'BRK.B','BKNG':'PCLN','PARA':'VIAC','WBA':'WAG','TFC':'BBT','KDP':'DPS','DOW':'DOW','CVS':'CVS','RTX':'UTX','FDS':'FDS','WELL':'HCN','WEC':'WEC','VTRS':'MYL','HWM':'ARNC','DTE':'DTE','COR':'ABC','GEV':'GEV','LHX':'HRS','CEG':'CEG'}); alias={k:v for k,v in alias.items() if k in ['META','ELV','RVTY','FI','XYZ','BKNG','WBA','WELL','COR']}
    lookup={}
    if not w.empty:
        w['norm']=w.ticker.map(normalize)
        for k,g in w.groupby(['year','snapshot_kind','norm']):
            if len(g)==1:lookup[k]=g.iloc[0]
    def classification(row):
        t=base(row.ticker.replace('YTD:',''));year=row.year
        kind='2026_end_provisional' if year==2026 and row.universe=='user_supplied_roster' else 'year_start'
        # Try exact ticker first, then explicitly dated rename alias; historical labels are scoped by year.
        for key in [t,alias.get(t,'')]:
            z=lookup.get((year,kind,key))
            if z is not None:
                return [z.get('name'),z.get('sector'),z.get('industry'),z.get('revision_timestamp'),z.get('snapshot_url'),'exact_dated_ticker' if key==t else 'explicit_rename_alias']
        return [None,None,None,None,None,'unclassified']
    full[['classified_name','sector','industry','class_date','class_url','class_match']]=pd.DataFrame([classification(x) for x in full.itertuples()],index=full.index)
    # Security-series labels remain the primary universe, separate from issuer-level sensitivity.
    full['sector']=full.sector.replace({'Communications Services':'Communication Services','Telecommunication Services':'Telecommunications Services'})
    full['security_id']=full.ticker
    issuer_map={'GOOG':'GOOGL','FOX':'FOXA','FOX-201903':'FOXA-201903','NWS':'NWSA','UA':'UAA'}
    issuer=full.copy();issuer['issuer_proxy_id']=issuer.security_id.replace(issuer_map)
    issuer=issuer.groupby(['year','issuer_proxy_id']).agg(annual_return=('annual_return','mean'),share_lines=('ticker','count')).reset_index()
    issuer=rank(issuer)
    issuer.to_csv(o/'issuer_proxy_annual.csv',index=False)
    issuer_s=summarize(issuer,['issuer_proxy_id'])
    issuer_s[issuer_s.observations>=10].sort_values('mean_percentile',ascending=False).to_csv(o/'issuer_proxy_primary_leaderboard.csv',index=False)
    full.to_csv(o/'annual_rankings.csv',index=False)
    full.sort_values(['year','rank']).groupby('year').head(5).to_csv(o/'annual_top5.csv',index=False)
    y[['ticker','reported_ticker','annual_return','rank','identity_status']].merge(hist26[['ticker','annual_return','rank']],on='ticker',how='outer',suffixes=('_supplied','_upstream')).to_csv(o/'2026_roster_return_comparison.csv',index=False)
    ycov=full.groupby('year').agg(ranked=('percentile','count'),sectors=('sector','count'),industries=('industry','count'),mean_percentile=('percentile','mean'),median_percentile=('percentile','median')).reset_index()
    audit=d.groupby('year').agg(beginning_members=('ticker','nunique'),returns_available=('annual_return','count'),exits=('exit_during_year','sum'),start_carried=('start_carried','sum'),end_carried=('end_carried','sum')).reset_index()
    audit.merge(ycov,on='year',how='left').to_csv(o/'yearly_coverage.csv',index=False)
    d.groupby(['year','status']).size().rename('count').reset_index().to_csv(o/'status_counts.csv',index=False)
    summary=summarize(full,['security_id'])
    names=full.assign(display_name=full.get('reported_name').fillna(full.classified_name)).dropna(subset=['display_name']).sort_values('year').groupby('security_id').display_name.last().rename('display_name')
    summary=summary.merge(names,on='security_id',how='left')
    summary.sort_values(['mean_percentile','observations'],ascending=False).to_csv(o/'all_security_summary.csv',index=False)
    summary[summary.observations>=10].sort_values(['mean_percentile','observations'],ascending=False).to_csv(o/'primary_leaderboard.csv',index=False)
    summary[summary.observations>=10].sort_values(['median_percentile','observations'],ascending=False).to_csv(o/'primary_median_leaderboard.csv',index=False)
    summarize(full,['security_id','decade']).to_csv(o/'security_decades.csv',index=False)
    summarize(hist,['ticker']).sort_values('mean_percentile',ascending=False).to_csv(o/'historical_only_summary.csv',index=False)
    strict=summarize(pd.concat([hist,hist26],ignore_index=True),['ticker'])
    strict[strict.observations>=10].sort_values('mean_percentile',ascending=False).to_csv(o/'strict_start_cohort_leaderboard_1971_2026.csv',index=False)
    # Observed-year geometric mean; not a continuous-investment CAGR if observations are nonconsecutive.
    geom=full.groupby('security_id').annual_return.apply(lambda r: -1.0 if (r==-1).any() else np.expm1(np.log1p(r).mean())).rename('geometric_mean_observed_return')
    summary=summary.merge(geom,on='security_id')
    for metric,name in [('mean_percentile','primary_leaderboard'),('median_percentile','primary_median_leaderboard')]:
        summary[summary.observations>=10].sort_values([metric,'observations'],ascending=False).to_csv(o/f'{name}.csv',index=False)
    summary.sort_values('mean_percentile',ascending=False).to_csv(o/'all_security_summary.csv',index=False)
    dec=summarize(full,['security_id','decade'])
    persistence=[]
    for a1,a2 in zip(sorted(dec.decade.unique())[:-1],sorted(dec.decade.unique())[1:]):
        v=dec[(dec.decade==a1)&(dec.observations>=3)].merge(dec[(dec.decade==a2)&(dec.observations>=3)],on='security_id',suffixes=('_a','_b'))
        persistence.append({'decade_a':a1,'decade_b':a2,'shared_ids':len(v),'spearman_mean_percentile':v.mean_percentile_a.rank().corr(v.mean_percentile_b.rank()) if len(v)>2 else None})
    pd.DataFrame(persistence).to_csv(o/'security_decade_persistence.csv',index=False)
    if (i/'crsp_permnos.csv').exists():
        perm=pd.read_csv(i/'crsp_permnos.csv').rename(columns={'label':'security_id'})
        ident=full.groupby('security_id').year.agg(['min','max','count']).reset_index().merge(perm,on='security_id',how='left')
        ident['permno_shared_with_other_label']=ident.permno.notna()&ident.permno.duplicated(keep=False)
        ident.to_csv(o/'security_identity_audit.csv',index=False)
    for field in ['sector','industry']:
        labelled=full.dropna(subset=[field]).copy();labelled=labelled[labelled[field].astype(str).str.strip().ne('')]
        stats=summarize(labelled,[field]);annual=summarize(labelled,[field,'year'])
        # Primary equal-year statistics: each annual industry cross-section has equal weight.
        equal=annual.groupby(field).agg(equal_year_mean_percentile=('mean_percentile','mean'),median_annual_mean_percentile=('mean_percentile','median'),sd_annual_mean_percentile=('mean_percentile','std'),equal_year_top_decile_frequency=('top_decile_frequency','mean'),equal_year_bottom_decile_frequency=('bottom_decile_frequency','mean'),equal_year_above_median_frequency=('above_median_frequency','mean'),mean_members_per_year=('observations','mean')).reset_index()
        stats.merge(equal,on=field).sort_values('equal_year_mean_percentile',ascending=False).to_csv(o/f'{field}_summary.csv',index=False)
        annual.to_csv(o/f'{field}_annual.csv',index=False)
        annual['decade']=(annual.year//10)*10
        idec=annual.groupby([field,'decade']).agg(n_years=('year','nunique'),n_observations=('observations','sum'),equal_year_mean=('mean_percentile','mean')).reset_index()
        pairs=[]
        for dec1,dec2 in zip(sorted(idec.decade.unique())[:-1],sorted(idec.decade.unique())[1:]):
            g=idec[(idec.decade==dec1)&(idec.n_years>=3)&(idec.n_observations>=10)].merge(idec[(idec.decade==dec2)&(idec.n_years>=3)&(idec.n_observations>=10)],on=field,suffixes=('_a','_b'))
            pairs.append({'decade_a':dec1,'decade_b':dec2,'shared_groups':len(g),'spearman_equal_year_mean':g.equal_year_mean_a.rank().corr(g.equal_year_mean_b.rank()) if len(g)>2 else None})
        pd.DataFrame(pairs).to_csv(o/f'{field}_decade_persistence.csv',index=False)

        summarize(labelled,[field,'decade']).merge(annual.groupby([field,'decade']).mean_percentile.mean().rename('equal_year_mean_percentile').reset_index(),on=[field,'decade']).to_csv(o/f'{field}_decades.csv',index=False)
    harmonic=full.dropna(subset=['industry']).copy()
    harmonic['historical_industry_family']=harmonic.industry.replace({'Semiconductor Materials & Equipment':'Semiconductor Equipment','Passenger Airlines':'Airlines','Environmental Services':'Environmental & Facilities Services'})
    hf=summarize(harmonic,['historical_industry_family'])
    ha=summarize(harmonic,['historical_industry_family','year'])
    hf=hf.merge(ha.groupby('historical_industry_family').agg(equal_year_mean_percentile=('mean_percentile','mean'),equal_year_top_decile_frequency=('top_decile_frequency','mean'),equal_year_bottom_decile_frequency=('bottom_decile_frequency','mean')).reset_index(),on='historical_industry_family')
    hf.sort_values('equal_year_mean_percentile',ascending=False).to_csv(o/'industry_family_sensitivity.csv',index=False)
    assert full.groupby('year').percentile.mean().sub(50).abs().max()<1e-9
    assert full.percentile.between(0,100).all()
    assert not full.duplicated(['year','security_id']).any()
    manifest={'input_sha256':{f.name:sha(f) for f in i.iterdir() if f.is_file() and (f.name in ('prices.parquet','membership_intervals.parquet','exit_gaps.csv','no_trade_days.csv','S&P500 Return YTD 2026.ods','crsp_permnos.csv') or re.match(r'wiki_\d{4}\.csv$',f.name))},'historical_observations':len(hist),'supplied_observations':len(y),'ranked_years':int(full.year.nunique()),'security_labels':int(full.security_id.nunique()),'history_status':d.status.value_counts().to_dict(),'identity_2026':y.identity_status.value_counts().to_dict(),'classification_status':full.class_match.value_counts().to_dict(),'versions':{'duckdb':duckdb.__version__,'pandas':pd.__version__,'numpy':np.__version__},'date_max':str(c.sql('select max(date) from prices').fetchall()[0][0])}
    (o/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    print(json.dumps({k:v for k,v in manifest.items() if k!='input_sha256'},indent=2))
if __name__=='__main__':main()

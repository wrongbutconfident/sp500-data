"""Extract frozen first-trading-day and preceding close marks for ALL securities.
Run: python extract_marks.py --prices /path/to/prices.parquet --no-trade /path/to/no_trade_days.csv
"""
import argparse, pathlib
import duckdb, pandas as pd
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prices',required=True); p.add_argument('--no-trade',required=True)
    p.add_argument('--cohort',default='input/cohort.csv'); p.add_argument('--out',default='input/first_day_marks.csv')
    a=p.parse_args()
    d=pd.read_csv(a.cohort)
    cal=d.loc[d.year>=1995,['year','base_day','first_day']].drop_duplicates()
    assert len(cal)==32
    c=duckdb.connect(); c.execute('SET threads=4'); c.register('cal',cal)
    sql="""WITH marks AS (SELECT p.ticker, p.date::DATE AS dt,p.adj_close,p.source
       FROM read_parquet(?) p JOIN (SELECT base_day AS dt FROM cal UNION SELECT first_day AS dt FROM cal) d ON p.date::DATE=d.dt::DATE),
       pairs AS (SELECT q.year,p.ticker, p.adj_close AS first_adj, p.source AS first_source,
       b.adj_close AS base_adj,b.source AS base_source,q.first_day,q.base_day
       FROM cal q JOIN marks p ON p.dt=q.first_day::DATE
       LEFT JOIN marks b ON b.dt=q.base_day::DATE AND b.ticker=p.ticker)
       SELECT * FROM pairs ORDER BY year,ticker"""
    z=c.execute(sql,[a.prices]).df()
    no=pd.read_csv(a.no_trade); keys=set(zip(no.ticker,no.date.astype(str)))
    z['first_carried']=[(t,str(dt)) in keys or s=='carried-patch' for t,dt,s in zip(z.ticker,z.first_day,z.first_source)]
    z['base_carried']=[(t,str(dt)) in keys or s=='carried-patch' for t,dt,s in zip(z.ticker,z.base_day,z.base_source)]
    assert not z.duplicated(['year','ticker']).any()
    z.to_csv(a.out,index=False)
if __name__=='__main__': main()

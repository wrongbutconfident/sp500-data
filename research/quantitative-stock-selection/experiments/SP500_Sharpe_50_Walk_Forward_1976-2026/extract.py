"""Regenerate yearly daily-return sufficient statistics and first-close marks; frozen parquet required."""
import argparse, pathlib, hashlib
import duckdb, pandas as pd, numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--prices',required=True);p.add_argument('--input',default='input');a=p.parse_args();i=pathlib.Path(a.input)
 c=duckdb.connect();c.execute('set threads=4');c.execute('set memory_limit="3GB"')
 c.execute("create table prices as select ticker,date::date as dt,adj_close,source from read_parquet(?) where year(date)>=1970",[a.prices])
 assert c.sql('select count(*) from (select ticker,dt from prices group by 1,2 having count(*)>1)').fetchall()[0][0]==0
 c.execute('create table calendar as select dt,lag(dt) over(order by dt) as prev_dt from (select dt from prices group by dt having count(*)>=100)')
 cal=c.sql('select * from calendar order by dt').df()
 rf=pd.read_csv(i/'DTB3.csv',parse_dates=['observation_date']);rf.DTB3=pd.to_numeric(rf.DTB3,errors='coerce');rf=rf.dropna().sort_values('observation_date')
 # Use rate strictly before the prior close date (one additional day publication buffer).
 cal['dt']=cal.dt.astype('datetime64[ns]');cal['prev_dt']=cal.prev_dt.astype('datetime64[ns]')
 cal=pd.merge_asof(cal.sort_values('dt'),rf,left_on='dt',right_on='observation_date',direction='backward',allow_exact_matches=False)
 cal['rate_lag']=cal.DTB3.shift(1);cal['rate_date']=cal.observation_date.shift(1)
 # Discount yield d: 91 day bill price 1-d*91/360; implied holding yield over actual calendar interval.
 cal['rf']=((1/(1-cal.rate_lag/100*91/360))**((cal.dt-cal.prev_dt).dt.days/91)-1)
 assert cal.loc[cal.dt.dt.year>=1971,'rf'].notna().all()
 cal.to_csv(i/'calendar_rf.csv',index=False);c.register('calrf',cal)
 no=pd.read_csv(i/'no_trade_days.csv',parse_dates=['date']);c.register('no',no)
 c.execute("""create table valid as select p.* from prices p anti join no n on p.ticker=n.ticker and p.dt=n.date::date where p.adj_close>0 and isfinite(p.adj_close) and p.source!='carried-patch'""")
 c.execute("""create table year_stats as with days as (
 select p.ticker,p.dt,year(p.dt) yr,p.adj_close, c.prev_dt,c.rf,
 lag(p.dt) over(partition by p.ticker order by p.dt) as lag_dt,
 lag(p.adj_close) over(partition by p.ticker order by p.dt) as lag_price
 from valid p join calrf c on p.dt=c.dt::date),
 rets as (select *,case when prev_dt=lag_dt and rf is not null then adj_close/lag_price-1 end as r from days)
 select ticker,yr as year,count(r) n, sum(r) sum_r,sum(r*r) sum_r2,sum(r-rf) sum_ex,sum((r-rf)*(r-rf)) sum_ex2,
 sum(case when r is not null then least(r-rf,0)^2 end) downside2, sum(ln(1+r)) sum_log, max(r) max_r,min(r) min_r,
 min(dt) first_valid,max(dt) last_valid,count(*) valid_marks
 from rets where yr between 1971 and 2025 group by 1,2""")
 c.sql('select * from year_stats order by ticker,year').df().to_csv(i/'year_stats.csv',index=False)
 co=pd.read_csv(i/'cohort.csv'); dates=co[co.year>=1976][['year','base_day','first_day']].drop_duplicates()
 c.register('dates',dates)
 marks=c.sql("""select q.year,p.ticker,p.adj_close first_adj,p.source first_source,b.adj_close base_adj,b.source base_source,q.first_day,q.base_day
 from dates q join prices p on p.dt=q.first_day::date left join prices b on b.ticker=p.ticker and b.dt=q.base_day::date""").df()
 keys=set(zip(no.ticker,no.date.dt.strftime('%Y-%m-%d')))
 marks['first_carried']=[(t,str(dt)) in keys or s=='carried-patch' for t,dt,s in zip(marks.ticker,marks.first_day,marks.first_source)]
 marks['base_carried']=[(t,str(dt)) in keys or s=='carried-patch' for t,dt,s in zip(marks.ticker,marks.base_day,marks.base_source)]
 assert not marks.duplicated(['year','ticker']).any()
 marks.sort_values(['year','ticker']).to_csv(i/'first_day_marks.csv',index=False)
if __name__=='__main__':main()

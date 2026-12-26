import pandas as pd, pathlib, urllib.request, urllib.parse, json, concurrent.futures, time
a=pd.read_csv('candidates.csv')
out=pathlib.Path('long_world');out.mkdir(exist_ok=True)
start=int(pd.Timestamp('1950-01-01',tz='UTC').timestamp());end=int(pd.Timestamp('2026-12-25',tz='UTC').timestamp())
def get(t):
 p=out/(t+'.json')
 if p.exists():return t,'cached'
 e=''
 for host in ('query1.finance.yahoo.com','query2.finance.yahoo.com','query1.finance.yahoo.com'):
  try:
   url=f'https://{host}/v8/finance/chart/{urllib.parse.quote(t)}?period1={start}&period2={end}&interval=1d&events=div%2Csplits&includeAdjustedClose=true'
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25) as r: raw=r.read()
   d=json.loads(raw)['chart']['result'][0]
   assert d['meta']['currency']=='USD',d['meta']
   assert len(d['timestamp'])>0
   p.write_bytes(raw)
   return t,f"{len(d['timestamp'])} {d['meta']['currency']} {d['meta'].get('shortName')}"
  except Exception as ex:e=str(ex);time.sleep(.5)
 return t,'FAILED '+e
missing=['ASML','AZN','BWXT','CNI','CP','FCFS','FNV','NVO','NVS','OR','RELX','RGLD','SAP','TRI','TSM','WCN','WPM']
order=['SPY','RSP','^GSPC','^SP500TR','^IRX']+missing+[x for x in a.Symbol if x not in missing]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 for result in pool.map(get,order):print(*result,flush=True)

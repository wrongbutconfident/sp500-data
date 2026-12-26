"""Download dated Wikipedia revisions, independently of the return dataset."""
import concurrent.futures, subprocess, urllib.parse, pandas as pd, io, json, pathlib, time, sys
from datetime import date
ROOT=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'input')
ROOT.mkdir(exist_ok=True,parents=True)
API='https://en.wikipedia.org/w/api.php'
HEAD={'User-Agent':'HistoricalSAndPResearch/1.0 (noncommercial historical analysis)'}
def fetch(year):
    cutoff=f'{year-1}-12-31T23:59:59Z' if year<=2026 else '2026-12-22T23:59:59Z'
    q={'action':'query','prop':'revisions','titles':'List of S&P 500 companies','rvstart':cutoff,'rvlimit':1,'rvprop':'ids|timestamp','format':'json'}
    for attempt in range(2):
        try:
            r=json.loads(subprocess.check_output(['curl','-fLsS','--max-time','40','-A',HEAD['User-Agent'],API+'?'+urllib.parse.urlencode(q)]))
            rev=next(iter(r['query']['pages'].values()))['revisions'][0]
            url=f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}"
            r=subprocess.check_output(['curl','-fLsS','--max-time','50','-A',HEAD['User-Agent'],url]).decode()
            tabs=pd.read_html(io.StringIO(r))
            for df in tabs:
                df.columns=[' '.join(str(c) for c in col if 'Unnamed:' not in str(c)) if isinstance(col,tuple) else str(col) for col in df.columns]
                cols={str(c).strip().lower():c for c in df.columns}
                sym=next((cols[c] for c in ['symbol','ticker symbol','ticker'] if c in cols),None)
                sector=next((v for k,v in cols.items() if 'sector' in k),None)
                industry=next((v for k,v in cols.items() if 'sub-industry' in k or 'subindustry' in k or 'sub industry' in k or k=='industry'),None)
                if sym is None or len(df)<300 or (sector is None and industry is None): continue
                name=next((cols[c] for c in ['security','company','company name','name'] if c in cols),None)
                d=pd.DataFrame({'ticker':df[sym],'name':df[name] if name else '', 'sector':df[sector] if sector else '', 'industry':df[industry] if industry else ''})
                d['year']=min(year,2026);d['snapshot_kind']='year_start' if year<=2026 else '2026_end_provisional';d['revision_id']=rev['revid'];d['revision_timestamp']=rev['timestamp'];d['snapshot_url']=url
                d.to_csv(ROOT/f'wiki_{year}.csv',index=False);return year,len(d),sector,industry,rev['timestamp']
            return year,'no suitable table',[(len(t),list(t.columns)[:8]) for t in tabs[:4]]
        except Exception as e:
            if attempt: return year,str(e)
            time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    results=[]
    for x in ex.map(fetch,range(2007,2028)):
        print(x,flush=True);results.append(x)
(ROOT/'wiki_fetch_log.json').write_text(json.dumps(results,indent=2))

"""Offline targeted regression of actual upstream routines using frozen inputs.
Pass upstream source directory and frozen data directory. For ANSS the fill table
is reconstructed from frozen Ansys observations, not claimed to be the upstream
8.5 MB patch file itself. No network or release writes.
"""
import ast, importlib.util, pathlib, tempfile, sys, pandas as pd, numpy as np
up=pathlib.Path(sys.argv[1]).resolve(); frozen=pathlib.Path(sys.argv[2]).resolve()
a=ast.parse((up/'fetch_prices.py').read_text())
fn=next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name=='membership_spans')
main=next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name=='main')
keep=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='keep')
with tempfile.TemporaryDirectory() as td:
 root=pathlib.Path(td); dst=root/'data/universe';dst.mkdir(parents=True)
 (dst/'membership_intervals.parquet').symlink_to(frozen/'membership_intervals.parquet')
 env=dict(ROOT=root,pd=pd)
 exec(compile(ast.Module(body=[fn],type_ignores=[]),'<upstream membership_spans>','exec'),env)
 spans=env['membership_spans']();iv=pd.read_parquet(frozen/'membership_intervals.parquet')
 old=iv.groupby('ticker').end.max();rejoined=[t for t in spans if pd.isna(spans[t][1]) and pd.notna(old[t])]
 assert all(pd.isna(spans[t][1]) for t in iv.loc[iv.end.isna(),'ticker'].unique())
 print('membership_spans open re-entry corrected',len(rejoined))
 # Extract actual nested keep, replacing external dependencies with local fixtures.
 factory=ast.parse('def factory():\n saved,dropped=0,0\n return keep').body[0]
 factory.body.insert(1,keep);ast.fix_missing_locations(factory)
 env.update(spans=spans,open_members={t for t,x in spans.items() if pd.isna(x[1])},recycled=[],truncated=[],RAW=root,NY_TODAY=pd.Timestamp('2026-12-26'),guard_truncation=lambda t,df:(df,False))
 exec(compile(ast.Module(body=[factory],type_ignores=[]),'<upstream keep>','exec'),env)
 df=pd.DataFrame({'Close':np.full(20,15.)},index=pd.bdate_range('2026-11-23',periods=20,name='Date'))
 assert env['factory']()('ANSS',df) is False
 assert not (root/'ANSS.parquet').exists()
 assert env['factory']()(rejoined[0],df) is True
 print('reused ANSS rejected; current rejoined member accepted')
 # Import actual adjustment routines; all writes limited to the temporary fixture.
 spec=importlib.util.spec_from_file_location('adjustment',up/'compute_adjusted.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 raw=pd.read_parquet(frozen/'prices.parquet',filters=[('ticker','==','ANSS')]).sort_values('date')
 assert len(raw)==7312 and raw.date.max()==pd.Timestamp('2025-07-16')
 mod.ENDS=pd.read_csv(up/'series_end.csv',parse_dates=['last_day'])
 mod.PATCHES=raw.drop(columns='adj_close').assign(action='fill')
 mod.OVERRIDES=root/'override.csv';mod.RESCALE_F=root/'rescale.csv'
 stub=raw.iloc[:20].drop(columns='adj_close').copy();stub['date']=df.index;stub['source']='yahoo'
 trimmed=mod.apply_series_end(stub,'ANSS');assert trimmed.empty
 restored=mod.apply_patches(trimmed,'ANSS'); assert len(restored)==7312
 adj=mod.adjust_one(restored)
 err=float(np.max(np.abs(adj.adj_close.to_numpy()-raw.adj_close.to_numpy())))
 print('ANSS frozen rows',len(raw),'stub trimmed',len(stub),'restored max adjusted close error',err)
 assert np.allclose(adj.adj_close,raw.adj_close,rtol=1e-10,atol=1e-9)
 mod.RESCALE_F=up/'dividend_rescale.csv'
 pd.DataFrame({'ticker':['IP'],'date':['2026-12-07'],'split_factor':[1]}).to_csv(mod.OVERRIDES,index=False)
 ip=pd.DataFrame({'ticker':['IP','IP'],'date':pd.to_datetime(['2026-10-01','2026-12-07']),'dividends':[.463/1.118,0.],'stock_splits':[1.,1.118],'source':['yahoo','yahoo']})
 adj=mod.apply_overrides(ip)
 assert abs(adj.dividends.iloc[0]-.463)<1e-8 and adj.stock_splits.iloc[1]==1.
 print('IP synthetic dividend basis and split override passed')
print('targeted upstream regression checks passed')

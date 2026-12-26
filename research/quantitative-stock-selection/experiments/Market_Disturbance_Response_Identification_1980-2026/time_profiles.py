"""Descriptive time series for the explicitly nominated examples; not an investable ranking."""
from experiment import *
CANDIDATES=['MSFT','AZO','ORLY','WMT','TJX','ROST','CALM','RGLD','FNV','ROL','SNPS','CDNS','HEI','TDG','TPL','LLY','NVO','LIN','JNJ','PG']
def main():
 R=pd.read_parquet(ROOT/'coord/inputs/sp500_returns.parquet');B=pd.read_parquet(ROOT/'coord/inputs/benchmark_returns.parquet');M=pd.read_parquet(ROOT/'coord/inputs/membership.parquet')
 names=[n for n in CANDIDATES if n in R.columns];D=R.index;X=np.log1p(R[names].to_numpy());y=np.log1p(B.equal.reindex(D).to_numpy())[:,None];rows=[]
 for d in np.r_[np.flatnonzero(D.to_period('M')[1:]!=D.to_period('M')[:-1]),len(D)-1]:
  date=D[d]
  if date.year<1980:continue
  active=set(M.loc[(M.start<=date)&(M.end.isna()|(M.end>date)),'ticker'])
  for w in [21,63,126,252,756,1260]:
   if d+1<w:continue
   x=X[d-w+1:d+1];p=y[d-w+1:d+1];a=stats(x,p,min_n=int(np.ceil(.9*w)))
   for i,t in enumerate(names):
    if t in active:rows.append(dict(date=date,ticker=t,lookback=w,**{k:v[i] for k,v in a.items()}))
 pd.DataFrame(rows).to_csv(O/'candidate_month_end_profiles.csv',index=False)
if __name__=='__main__':main()

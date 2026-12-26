"""Additional checks and comparison of supplied YTD returns vs strict cohort."""
import pandas as pd,numpy as np
from pathlib import Path
def main():
    i=Path('input');o=Path('results')
    a=pd.read_csv(o/'annual_results.csv')
    h=pd.read_csv(o/'holdings_audit.csv',low_memory=False)
    p=h[(h.execution=='first_close')&(h.missing_end_assumption==0)]
    s=p[p.strategy!='EW500_annual']
    assert (s.last_observation<s.year).all() and (s.observations>=10).all()
    assert np.allclose(p.groupby(['strategy','year']).target_weight.sum(),1)
    assert (s.groupby(['strategy','year']).size().values==s.groupby(['strategy','year']).portfolio_size.first().values).all()
    z=p[p.source_status.str.startswith('ok_exit')].copy()
    z.to_csv(o/'exit_proxy_holdings.csv',index=False)
    q=h[(h.year==2026)&(h.execution=='prior_close_idealized')&(h.missing_end_assumption==0)].copy()
    y=pd.read_csv(i/'2026_supplied_rankings.csv')[['ticker','annual_return']].rename(columns={'annual_return':'supplied_return'})
    q=q.merge(y,on='ticker',how='left',validate='many_to_one')
    q['common_weight']=q.target_weight.where(q.supplied_return.notna(),0.)
    q['supplied_weighted_return']=q.common_weight*q.supplied_return.fillna(0)
    q['upstream_common_weighted_return']=q.common_weight*q.realized_return
    q.to_csv(o/'2026_attachment_comparison_holdings.csv',index=False)
    qq=q.groupby('strategy').agg(selected=('ticker','size'),matched=('supplied_return','count'),weight_covered=('common_weight','sum'),supplied_sum=('supplied_weighted_return','sum'),upstream_common_sum=('upstream_common_weighted_return','sum')).reset_index()
    qq['attachment_common_weight_return']=qq.supplied_sum/qq.weight_covered
    qq['upstream_common_weight_return']=qq.upstream_common_sum/qq.weight_covered
    qq.to_csv(o/'2026_attachment_comparison.csv',index=False)
    # Stress the zero-mark assumption on unavailable overnight marks separately:
    # approximate direct wealth loss, keeping subsequent allocations/costs fixed.
    # This is NOT combined with the -100% endpoint scenario (could double count).
    t=a[(a.execution=='first_close')&(a.missing_end_assumption==0)&(a.year<=2025)].copy()
    assert (t.missing_overnight_weight<=1+t.overnight_return).all()
    t['overnight_stress_factor']=1-t.missing_overnight_weight/(1+t.overnight_return)
    t['stress_return']= (1+t.return_10bps)*t.overnight_stress_factor-1
    su=t.groupby('strategy').agg(base=('return_10bps',lambda x:np.prod(1+x)**(1/len(x))-1),stress=('stress_return',lambda x:np.prod(1+x)**(1/len(x))-1),max_unpriced_overnight_weight=('missing_overnight_weight','max')).reset_index()
    su.to_csv(o/'overnight_mark_stress.csv',index=False)
    print(su.to_string(index=False))
    print(qq[['strategy','matched','selected','weight_covered']].to_string(index=False))
if __name__=='__main__':main()

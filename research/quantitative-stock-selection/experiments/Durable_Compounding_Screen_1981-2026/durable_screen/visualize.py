from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;O=P/'results'
w=pd.read_csv(O/'SP_workload.csv');f=pd.read_csv(O/'SP_forward_summary.csv');s=pd.read_csv(O/'portfolio_summary.csv')
fig,ax=plt.subplots(1,2,figsize=(11,4.7),layout='constrained');colors=['#2b6b83','#479a7b','#946dab']
for l,c in zip([5,7,10],colors):
 a=w[(w.split=='all')&(w.cohort=='common10')&(w.method=='sharpe')&w.rule.str.startswith(f'{l}y_')].copy();a['t']=a.rule.str.split('_').str[-1].astype(float);a=a.sort_values('t');b=f[(f.split=='validation')&(f.cohort=='common10')&(f.method=='sharpe')&(f.horizon==5)&(f['mode']=='proxy')].set_index('rule').loc[a.rule]
 ax[0].plot(a.t,a.rejection_rate*100,'o-',label=f'{l} years',color=c)
 ax[1].plot(a.rejection_rate*100,b.false_negative_rate*100,'o-',label=f'{l} years',color=c)
 ax[1].fill_between(a.rejection_rate.to_numpy()*100,b.fn_low.to_numpy()*100,b.fn_high.to_numpy()*100,alpha=.10,color=c)
ax[0].set(xlabel='Minimum historical Sharpe',ylabel='Eligible observations rejected (%)',title='Historical research workload');ax[1].plot([0,100],[0,100],'--',color='gray',label='Equal rejection and miss rate');ax[1].set(xlabel='Historical rejection rate (%)',ylabel='Future top-quintile stocks rejected (%)',title='Validation: 5-year forward compounding')
for x in ax:x.legend(frameon=False);x.grid(alpha=.2)
fig.savefig(O/'screen_tradeoff.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5),layout='constrained');
for l,c in zip([5,7,10],colors):
 a=s[(s.period=='full')&(s.cost_bps==10)&s.rule.str.startswith(f'{l}y_')].copy();a['t']=a.rule.str.split('_').str[-1].astype(float);a=a.sort_values('t');ax.plot(a.t,a.sharpe,'o-',label=f'{l} years',color=c)
base=s.query('rule=="unrestricted" and period=="full" and cost_bps==10').sharpe.iloc[0];ax.axhline(base,ls='--',label='Unrestricted minimum variance',color='black');ax.set(xlabel='Minimum historical Sharpe',ylabel='Realized portfolio Sharpe',title='Minimum-variance 50, 1981–2025, 10 bps');ax.grid(alpha=.2);ax.legend(frameon=False);fig.savefig(O/'portfolio_sharpe.png',dpi=170);plt.close(fig)
# Recovery Kaplan-Meier: incident fail after prior pass; exit or data loss right-censored.
for u in ['SP','World']:
 r=pd.read_csv(O/f'{u}_recovery_spells.csv');rows=[]
 for (cohort,rule),g in r.groupby(['cohort','rule']):
  survival=1.;median=np.nan
  for t in range(1,11):
   risk=sum(g.years>=t);events=sum((g.years==t)&g.recovered)
   if risk:survival*=1-events/risk
   if survival<=.5 and np.isnan(median):median=t
   rows.append((u,cohort,rule,t,len(g),risk,events,1-survival,median))
 pd.DataFrame(rows,columns=['universe','cohort','rule','year','incident_spells','at_risk','recoveries','km_recovery','median_latency_if_reached']).to_csv(O/f'{u}_recovery_summary.csv',index=False)

from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path('charts');D.mkdir(exist_ok=True)
S=pd.read_csv('method_summary.csv.gz');Z=pd.read_csv('locked_results.csv.gz');C=pd.read_csv('curve_summary.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
colors=['#3477a5','#d68a2e','#118c70','#99659e']
# common baseline vs three synchronization proxies
d=S[(S.universe=='SP500')&(S.split=='reused_test')&(S.lookback==5)&(S.alignment=='lagged')&(S.regime=='all')]
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for label,window,measure,metric,q,c in [('Ordinary daily-market exposure (weekly return)',0,'ordinary','ordinary_neg_corr',1.,colors[0]),('Average pairwise correlation',21,'pairwise','neg_corr',.2,colors[1]),('PCA share',21,'pca','neg_corr',.2,colors[2]),('Directional agreement',21,'agreement','neg_corr',.2,colors[3])]:
 a=d[(d.window==window)&(d.sync_measure==measure)&(d.metric==metric)&(d.q==q)].sort_values('horizon')
 ax.plot(a.horizon,a.common_corr_ic,'o-',label=label,color=c)
ax.set(xlabel='Forward horizon (years)',ylabel='Rank IC to future high-sync correlation',xticks=[1,3,5],title='Predicting resistance during future high synchronization');ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.2);fig.savefig(D/'synchronization_prediction.png');plt.close(fig)
# quintile response average
d=C[(C.universe=='SP500')&(C.lookback==5)&(C.horizon==3)&(C.window==21)&(C.alignment=='lagged')]
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for i,(_,r) in enumerate(d.iterrows()):
 ax.plot(range(1,6),[r['q'+str(k)] for k in range(1,6)],'o-',color=colors[i],label=r.sync_measure+' historical')
 ax.plot(range(1,6),[r['f_q'+str(k)] for k in range(1,6)],'--',color=colors[i],alpha=.7,label=r.sync_measure+' forward')
ax.set(xlabel='Market synchronization quintile (low to high)',ylabel='Mean stock / leave-one-out market correlation',xticks=range(1,6),title='Average synchronization response curves');ax.legend(frameon=False,ncol=2,fontsize=8);ax.grid(alpha=.2);fig.savefig(D/'response_curves.png');plt.close(fig)
# diagnostic examples
q=pd.read_csv('diagnostic_short_Jan2026.csv');q=q[(q.lookback==5)&(q.window==21)&(q.alignment=='current')&(q.sync_measure=='pairwise')]
p=(-q.pivot(index='ticker',columns='regime',values='neg_corr')).reindex(columns=['all','up','down'])
fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained');im=ax.imshow(p,cmap='RdBu_r',vmin=-.7,vmax=.7,aspect='auto')
ax.set(xticks=np.arange(3),xticklabels=['All high-sync','Upward state','Downward state'],yticks=np.arange(len(p)),yticklabels=p.index,title='Held-out stock synchronization correlation (World84 reference)')
for i in range(len(p)):
 for j in range(3):ax.text(j,i,f'{p.iloc[i,j]:.2f}',ha='center',va='center')
fig.colorbar(im,ax=ax,label='Correlation');fig.savefig(D/'diagnostic_examples.png');plt.close(fig)
# state history highlight one reference monthly
d=pd.read_csv('market_state_series.csv.gz',parse_dates=['date']);d=d[(d.universe=='SP500')&(d.window==21)]
fig,ax=plt.subplots(figsize=(10,4),layout='constrained');ax.plot(d.date,d.pairwise,color=colors[0],lw=.65,label='Mean pairwise corr');ax.plot(d.date,d.pca,color=colors[1],lw=.65,alpha=.75,label='PC1 variance share');ax.set(ylabel='Synchronization',title='Point-in-time S&P 500 synchronization (21 trading days)');ax.legend(frameon=False);ax.grid(alpha=.15);fig.savefig(D/'historical_synchronization.png');plt.close(fig)
# fixed threshold comparison
x=pd.read_csv('SP500_fixed_threshold.csv');d=x[x.alignment=='lagged'].groupby(['metric','horizon']).corr_ic.mean().unstack()
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for i,k in enumerate(['ordinary_neg_corr','conditional_neg_corr','delta_corr']):ax.plot([1,3,5],d.loc[k,[1,3,5]],'o-',label=k.replace('_',' '),color=colors[i])
ax.axhline(0,color='#888888',lw=.7);ax.set(xlabel='Forward years',ylabel='Rank IC',xticks=[1,3,5],title='Fixed historical high-sync cutoff: conditional versus ordinary correlation');ax.legend(frameon=False);ax.grid(alpha=.2);fig.savefig(D/'fixed_threshold_comparison.png');plt.close(fig)
print('Charts',len(list(D.glob('*.png'))))

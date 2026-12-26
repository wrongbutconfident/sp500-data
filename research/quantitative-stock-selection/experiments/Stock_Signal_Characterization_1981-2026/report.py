from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path('charts');D.mkdir(exist_ok=True)
A=pd.concat([pd.read_parquet(p) for p in Path('.').glob('*_amplitude_check.parquet')])
K=['universe','lookback','horizon','mode','estimator','band']
fields=['amplitude_ic','raw_vol_ic','incremental_ic','share_ic','centroid_ic','dominant_band_lift']
a=[]
for split,d in [('development',A[A.origin+A.horizon<=2011]),('reused_test',A[A.origin>=2011]),('full',A)]:
 g=d.groupby(K);z=g[fields].mean();z['origins']=g.size();z['mean_n']=g.n.mean();z['split']=split;a.append(z.reset_index())
AS=pd.concat(a);AS.to_csv('amplitude_summary.csv',index=False)
x=A[(A.universe=='SP500')&(A.origin>=2011)&((A.origin-2011)%A.horizon==0)]
out=[]
for field in ['incremental_ic','share_ic','centroid_ic','dominant_band_lift']:
 g=x.groupby(K)[field].agg(['count','mean','std']).reset_index();g=g[g['count']>=3].copy()
 g['se']=g['std']/np.sqrt(g['count']);c=t.ppf(.975,g['count']-1);g['lo95']=g['mean']-c*g.se;g['hi95']=g['mean']+c*g.se;g['p']=2*t.sf(abs(g['mean']/g.se),g['count']-1);g['metric']=field;out.append(g)
C=pd.concat(out,ignore_index=True)
def adj(p,by=False):
 a=np.array(p);ok=np.isfinite(a);r=a[ok];n=len(r);i=np.argsort(r);z=r[i]*n/np.arange(1,n+1)
 if by:z*=np.sum(1/np.arange(1,n+1))
 o=np.full(len(a),np.nan);o[np.flatnonzero(ok)[i]]=np.minimum(1,np.minimum.accumulate(z[::-1])[::-1]);return o
C['q_BH']=adj(C.p);C['q_BY']=adj(C.p,True);C.to_csv('amplitude_uncertainty.csv',index=False)
P=pd.concat([pd.read_csv(p) for p in Path('.').glob('*_antiphase.csv.gz')])
pk=K+['group'];g=P.groupby(pk);ps=g[['selected','observed','past_corr','future_corr','future_negative_fraction','future_cancellation','past_coherence','future_coherence']].mean();ps['origins']=g.size();ps['total_selected']=g.selected.sum();ps['total_observed']=g['observed'].sum();ps.reset_index().to_csv('antiphase_summary.csv',index=False)
R=pd.read_csv('pair_summary.csv');S=pd.read_csv('stock_summary.csv');T=pd.read_csv('synthetic_controls.csv');W=pd.read_csv('wavelet_smoothing_sensitivity.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
colors=['#3477a5','#e6a23c','#1d9b79','#a34d71']
# Growth versus residual amplitude
d=S[(S.universe=='SP500')&(S.split=='reused_test')&(S.lookback==5)]
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for label,mode,est,band,c in [('Daily volatility','raw_return','ordinary','all',colors[0]),('Kalman residual amplitude','kalman_level','ordinary','all',colors[2]),('Linear growth','growth','linear','all',colors[1]),('EW growth','growth','ew','all',colors[3])]:
 z=d[(d['mode']==mode)&(d.estimator==est)&(d.band==band)].sort_values('horizon');ax.plot(z.horizon,z.ic_or_similarity,'o-',label=label,color=c)
ax.set(xticks=[1,3,5],xlabel='Forward horizon (years)',ylabel='Spearman rank IC',title='Amplitude persists; price growth is weakly predictive',ylim=(0,.8));ax.legend(frameon=False);ax.grid(alpha=.2);fig.savefig(D/'growth_vs_amplitude.png');plt.close(fig)
# Matched target amplitude and daily vol
d=AS[(AS.universe=='SP500')&(AS.split=='reused_test')&(AS.lookback==5)&(AS.horizon==1)&(AS['mode']=='raw_return')&(AS.estimator=='welch')&(AS.band!='shape')].copy();order=['2-5d','5-21d','21-63d'];d=d.set_index('band').reindex(order)
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');xx=np.arange(len(d));ax.bar(xx-.18,d.amplitude_ic,.36,label='Historical band amplitude',color=colors[0]);ax.bar(xx+.18,d.raw_vol_ic,.36,label='Historical daily volatility',color=colors[2]);ax.set(xticks=xx,xticklabels=order,ylabel='IC to same future band amplitude',title='Frequency-specific amplitude adds little to daily volatility',ylim=(0,.8));ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.savefig(D/'matched_amplitude_prediction.png');plt.close(fig)
# Phase predictive comparison
d=R[(R.universe=='SP500')&(R.split=='reused_test')&(R.lookback==5)&(R.horizon==1)&(R['mode']=='raw_return')&(R.estimator=='welch')].set_index('band').reindex(order)
fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
axs[0].bar(xx-.18,d.phase_alignment,.36,label='Actual matching pairs',color=colors[0]);axs[0].bar(xx+.18,d.phase_null,.36,label='Random pair reassignment',color=colors[1]);axs[0].set(xticks=xx,xticklabels=order,ylim=(0,1),title='Phase persistence mostly common',ylabel='Mean cosine alignment');axs[0].legend(frameon=False,fontsize=8)
axs[1].bar(xx-.18,d.cancel_ic,.36,label='Band phase/covariance',color=colors[0]);axs[1].bar(xx+.18,d.raw_corr_cancel_ic,.36,label='Ordinary daily correlation',color=colors[2]);axs[1].set(xticks=xx,xticklabels=order,ylim=(0,.65),title='Daily correlation predicts cancellation better',ylabel='Rank IC to future cancellation');axs[1].legend(frameon=False,fontsize=8);fig.savefig(D/'phase_and_cancellation.png');plt.close(fig)
# synthetic wavelet false coherence
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');d=W[W.band=='21-63d']
for c,k in zip(colors,['independent_walk','known_oscillator']):
 z=d[d.control==k];ax.plot(z.smoothing_cycles,z.mean_coherence,'o-',label=k.replace('_',' '),color=c)
ax.axhline(.5,color='#888888',ls='--',lw=1);ax.set(xlabel='Local smoothing (cycles)',ylabel='Mean wavelet coherence',ylim=(0,1.05),title='Short smoothing creates spurious wavelet coherence');ax.legend(frameon=False);ax.grid(alpha=.2);fig.savefig(D/'wavelet_null_calibration.png');plt.close(fig)
# diagnostic heatmap
q=pd.read_csv('diagnostic_Jan2026.csv');q=q[(q.lookback==5)&(q['mode']=='raw_return')&(q.estimator=='welch')&(q.ticker_b=='equal')];p=q.pivot(index='ticker_a',columns='band',values='corr').reindex(columns=['2-5d','5-21d','21-63d','63-126d','126-252d'])
fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained');im=ax.imshow(p,vmin=-.5,vmax=.5,cmap='RdBu_r',aspect='auto');ax.set(xticks=np.arange(len(p.columns)),xticklabels=p.columns,yticks=np.arange(len(p.index)),yticklabels=p.index,title='Held-out examples: band correlation with equal-weight S&P (Jan 2026)')
for i in range(len(p.index)):
 for j in range(len(p.columns)):ax.text(j,i,f'{p.iloc[i,j]:.2f}',ha='center',va='center',color='black',fontsize=9)
fig.colorbar(im,ax=ax,label='Normalized band covariance');fig.savefig(D/'diagnostic_band_correlations.png');plt.close(fig)
print('supp tests',len(C),'BY positive incremental',((C.q_BY<.05)&(C['mean']>0)&(C.metric=='incremental_ic')).sum(),'BY share',((C.q_BY<.05)&(C['mean']>0)&(C.metric=='share_ic')).sum())
print('antiphase 21–63d',ps.reset_index().query("universe=='SP500' and lookback==5 and horizon==1 and mode=='raw_return' and estimator=='welch' and band=='21-63d'")[['group','total_selected','total_observed','origins','future_negative_fraction','future_cancellation']].to_string(index=False))

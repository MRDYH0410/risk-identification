# -*- coding: utf-8 -*-
"""Publication-style multi-view attribution figures from fixed permutation results."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[2]
IN=ROOT/'compare_prediction'/'output'/'attribution_two_learners'/'importance_by_split.csv'
OUT=ROOT/'compare_prediction'/'output'/'attribution_two_learners'/'figures_multiview'; OUT.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(IN); df=df[df.outcome_z.isin([1,2,3])].copy()
learners=['Logistic','Ensemble']; outcomes=[1,2,3]
blue='#2A6F97'; orange='#D97757'; green='#4F8A70'; gray='#B8C2CC'; cmap='RdBu_r'
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'figure.dpi':180})

def save(fig,name):
 fig.savefig(OUT/name,dpi=300,bbox_inches='tight',facecolor='white'); plt.close(fig)

def norm_signed(x):
 a=np.nanmax(np.abs(x)); return x/(a if a else 1)

# Financial fingerprint: outcome-specific signed importance, encoded by color and rank-sized bubbles.
fd=df[df.group_type.eq('financial')]
overall=fd.groupby(['learner','group']).probability_drop.mean().groupby(level=0).mean()
top=(fd.groupby('group').probability_drop.mean().abs().sort_values(ascending=False).head(12).index.tolist())
labels={'firm_return_1y':'1-year firm return','tb3ms_decimal':'3-month T-bill rate','book_dd_proxy':'Book DD proxy','free_cash_flow_margin':'Free-cash-flow margin','lt_debt_total_assets':'LT debt / assets','market_equity_m':'Market equity','distance_to_default':'Distance to default','current_ratio':'Current ratio','quick_ratio':'Quick ratio','roa':'ROA','total_debt_equity_pct':'Debt / equity','asset_default_gap_ratio':'Asset-default gap'}
fig,axs=plt.subplots(1,2,figsize=(11,5.8),sharey=True)
for ax,L in zip(axs,learners):
 sub=fd[fd.learner.eq(L)].groupby(['group','outcome_z']).probability_drop.mean().unstack(fill_value=0).reindex(top)
 vals=sub.values; scaled=norm_signed(vals)
 ranks=pd.DataFrame(np.abs(vals),index=sub.index).rank(pct=True,axis=0).values
 for yi,g in enumerate(sub.index):
  for xi,z in enumerate(outcomes): ax.scatter(xi,yi,s=45+250*ranks[yi,xi],c=scaled[yi,xi],cmap=cmap,norm=TwoSlopeNorm(vcenter=0,vmin=-1,vmax=1),edgecolor='white',linewidth=.7)
 ax.set_xticks(range(3),['Type 1','Type 2','Type 3']); ax.set_title(L,loc='left',fontweight='bold'); ax.grid(axis='both',color='#E7EDF2',lw=.7); ax.set_axisbelow(True); ax.invert_yaxis(); ax.spines[['top','right','left','bottom']].set_visible(False)
axs[0].set_yticks(range(len(top)),[labels.get(x,x) for x in top]); axs[1].tick_params(labelleft=False)
fig.suptitle('Financial attribution fingerprints across failure paths',fontweight='bold',fontsize=13,y=.98)
fig.text(.5,.02,'Bubble area = within-outcome importance rank; color = signed contribution scaled within learner',ha='center',color='#52606D')
save(fig,'figure_02_financial_fingerprint.png')

# Role winner frequency: directly parallels MS2's top-role logic, but summarizes split stability.
rd=df[df.group_type.eq('role')]
roles=['Analyst','Operator','CEO','CFO','President','CTO','IR','Chair']
fig,axs=plt.subplots(1,2,figsize=(10.5,4.8),sharey=True)
for ax,L in zip(axs,learners):
 sub=rd[rd.learner.eq(L)]
 winners=sub.loc[sub.groupby(['split_id','outcome_z']).probability_drop.idxmax()]
 freq=winners.groupby(['outcome_z','group']).size().div(winners.groupby('outcome_z').size()).unstack(fill_value=0).T.reindex(roles).fillna(0)
 mean=sub.groupby(['group','outcome_z']).probability_drop.mean().unstack(fill_value=0).reindex(roles)
 cs=norm_signed(mean.values)
 for yi,r in enumerate(roles):
  for xi,z in enumerate(outcomes): ax.scatter(xi,yi,s=30+700*freq.loc[r,z],c=cs[yi,xi],cmap=cmap,norm=TwoSlopeNorm(vcenter=0,vmin=-1,vmax=1),edgecolor='white',linewidth=.8)
 ax.set_xticks(range(3),['Type 1','Type 2','Type 3']); ax.set_title(L,loc='left',fontweight='bold'); ax.grid(color='#E7EDF2',lw=.7); ax.set_axisbelow(True); ax.invert_yaxis(); ax.spines[:].set_visible(False)
axs[0].set_yticks(range(len(roles)),roles); axs[1].tick_params(labelleft=False)
fig.suptitle('Which speaker role most often carries the marginal textual signal?',fontweight='bold',fontsize=13)
fig.text(.5,.02,'Bubble area = share of validation splits in which the role ranks first; color = signed mean probability drop',ha='center',color='#52606D')
save(fig,'figure_03a_role_winners.png')

# Theme composition radar plots; positive shares remove scale domination and emphasize composition.
td=df[df.group_type.eq('theme')]; themes=['risk_uncertainty','risk_legal','risk_constraint','risk_external']; tlabels=['U','L','C','E']
ang=np.linspace(0,2*np.pi,len(themes),endpoint=False); aang=np.r_[ang,ang[0]]
fig,axs=plt.subplots(2,3,figsize=(12,7.4),subplot_kw={'polar':True})
for ri,L in enumerate(learners):
 for ci,z in enumerate(outcomes):
  ax=axs[ri,ci]; v=td[(td.learner==L)&(td.outcome_z==z)].groupby('group').probability_drop.mean().reindex(themes).clip(lower=0); v=v/(v.sum() if v.sum()>0 else 1); vv=np.r_[v.values,v.values[0]]
  ax.plot(aang,vv,color=blue if L=='Logistic' else orange,lw=2); ax.fill(aang,vv,color=blue if L=='Logistic' else orange,alpha=.20); ax.set_xticks(ang,tlabels,fontsize=8); ax.tick_params(axis='x',pad=7); ax.set_yticklabels([]); ax.grid(color='#DDE5EC'); ax.set_title(f'{L} · Type {z}',fontweight='bold',pad=20)
fig.subplots_adjust(hspace=.42,wspace=.34,top=.88,bottom=.10)
fig.text(.5,.02,'U = uncertainty  ·  L = legal/regulatory  ·  C = internal constraint  ·  E = external shock',ha='center',color='#52606D')
save(fig,'figure_03b_theme_profiles.png')

# Role-theme fingerprints by learner and outcome.
rtd=df[df.group_type.eq('role_theme')].copy(); rtd[['role','theme']]=rtd.group.str.split('|',expand=True)
theme_short={'risk_uncertainty':'Uncertainty','risk_legal':'Legal','risk_constraint':'Constraint','risk_external':'External'}
fig,axs=plt.subplots(2,3,figsize=(11,7),sharex=True,sharey=True)
for ri,L in enumerate(learners):
 for ci,z in enumerate(outcomes):
  ax=axs[ri,ci]; s=rtd[(rtd.learner==L)&(rtd.outcome_z==z)].groupby(['role','theme']).probability_drop.mean(); mat=s.unstack(fill_value=0).reindex(index=roles,columns=themes).fillna(0); val=norm_signed(mat.values); rk=pd.DataFrame(np.abs(mat.values)).rank(pct=True).values
  for yi in range(len(roles)):
   for xi in range(len(themes)): ax.scatter(xi,yi,s=20+250*rk[yi,xi],c=val[yi,xi],cmap=cmap,norm=TwoSlopeNorm(vcenter=0,vmin=-1,vmax=1),edgecolor='white',lw=.6)
  ax.set_title(f'{L} · Type {z}',fontweight='bold'); ax.grid(color='#E7EDF2',lw=.6); ax.set_axisbelow(True); ax.invert_yaxis(); ax.spines[:].set_visible(False)
for ax in axs[-1]: ax.set_xticks(range(4),[theme_short[x] for x in themes],rotation=25,ha='right')
for ax in axs[:,0]: ax.set_yticks(range(len(roles)),roles)
fig.suptitle('Role × theme textual fingerprints',fontweight='bold',fontsize=13,y=.99)
fig.text(.5,.01,'Bubble area = within-cell importance rank; color = signed contribution scaled within each learner-outcome panel',ha='center',color='#52606D')
save(fig,'figure_04_role_theme_fingerprints.png')

# Cross-modal bipartite priority network (descriptive co-priority, not an interaction estimator).
f0=pd.read_csv(IN); f0=f0[f0.outcome_z.eq(0)]
fig,axs=plt.subplots(1,2,figsize=(12,5.5))
for ax,L in zip(axs,learners):
 f=f0[(f0.learner==L)&(f0.group_type=='financial')].groupby('group').probability_drop.mean().clip(lower=0).nlargest(5); t=f0[(f0.learner==L)&(f0.group_type=='role_theme')].groupby('group').probability_drop.mean().clip(lower=0).nlargest(5); fn=f/(f.max() or 1); tn=t/(t.max() or 1)
 yf=np.linspace(.88,.12,len(f)); yt=np.linspace(.88,.12,len(t))
 for i,(a,wa) in enumerate(fn.items()):
  for j,(b,wb) in enumerate(tn.items()):
   w=np.sqrt(wa*wb)
   if w>=.48: ax.plot([.18,.82],[yf[i],yt[j]],color=blue,alpha=.08+.38*w,lw=.3+3.5*w,zorder=1)
 ax.scatter(np.full(len(f),.18),yf,s=250+520*fn.values,color=blue,edgecolor='white',zorder=3); ax.scatter(np.full(len(t),.82),yt,s=250+520*tn.values,color=orange,edgecolor='white',zorder=3)
 for y,n in zip(yf,f.index): ax.text(.13,y,labels.get(n,n),ha='right',va='center',fontsize=8)
 for y,n in zip(yt,t.index): ax.text(.87,y,n.replace('|',' × ').replace('risk_',''),ha='left',va='center',fontsize=8)
 ax.text(.18,.98,'Financial indicators',ha='center',fontweight='bold',color=blue); ax.text(.82,.98,'Textual fingerprints',ha='center',fontweight='bold',color=orange); ax.set_title(L,fontweight='bold',fontsize=11); ax.set_xlim(-.12,1.14); ax.set_ylim(0,1.04); ax.axis('off')
fig.suptitle('Cross-modal co-priority network',fontweight='bold',fontsize=13)
fig.text(.5,.02,'Node and edge weights combine within-modality normalized marginal importance; links are prioritization cues, not causal interactions',ha='center',color='#52606D')
save(fig,'figure_07_cross_modal_network.png')
print(OUT)

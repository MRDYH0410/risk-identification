from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt,seaborn as sns
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'compare_prediction'/'output'/'attribution_two_learners'; FIG=OUT/'figures'; FIG.mkdir(exist_ok=True); d=pd.read_csv(OUT/'importance_by_split.csv'); z=d[d.outcome_z==0]; learners=['Logistic','Ensemble']; sns.set_theme(style='whitegrid',font_scale=.9)
def save(fig,n): fig.tight_layout(); fig.savefig(FIG/n,dpi=240,bbox_inches='tight'); plt.close(fig)
# modality
g=z[z.group_type=='modality'].groupby(['learner','group']).probability_drop.agg(['mean','std']); x=np.arange(2); fig,ax=plt.subplots(figsize=(7.5,4.3)); w=.34
for j,l in enumerate(learners): ax.bar(x+(j-.5)*w,[g.loc[(l,k),'mean'] for k in ['Financial','Textual']],w,yerr=[g.loc[(l,k),'std'] for k in ['Financial','Textual']],capsize=3,label=l)
ax.set_xticks(x,['Financial block','Textual block']); ax.set_ylabel('True-class probability drop'); ax.set_title('Information-block attribution in Model C'); ax.legend(frameon=False); save(fig,'figure_01_modality.png')
# financial
gg=z[z.group_type=='financial'].groupby(['learner','group']).probability_drop.mean().unstack(0).fillna(0); top=gg.clip(lower=0).max(1).nlargest(8).index; fig,ax=plt.subplots(figsize=(8,4.8)); gg.loc[top].sort_values('Ensemble').plot.barh(ax=ax,color=['#4C78A8','#F58518']); ax.set_xlabel('Mean true-class probability drop'); ax.set_ylabel('Financial variable'); ax.set_title('Top financial drivers'); save(fig,'figure_02_financial.png')
# roles/themes
fig,axs=plt.subplots(1,2,figsize=(10,4.2));
for ax,typ,title in zip(axs,['role','theme'],['Speaker-role attribution','Risk-theme attribution']):
 q=z[z.group_type==typ].groupby(['group','learner']).probability_drop.mean().unstack().sort_values('Ensemble'); q.plot.barh(ax=ax,color=['#4C78A8','#F58518']); ax.set_xlabel('Probability drop'); ax.set_ylabel(''); ax.set_title(title); ax.legend(frameon=False)
save(fig,'figure_03_role_theme.png')
# role-theme heatmaps
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for ax,l in zip(axs,learners):
 q=z[(z.group_type=='role_theme')&(z.learner==l)].groupby('group').probability_drop.mean(); p=q.rename_axis('pair').reset_index(); p[['role','theme']]=p.pair.str.split('|',expand=True); h=p.pivot(index='role',columns='theme',values='probability_drop').reindex(columns=['risk_uncertainty','risk_legal','risk_constraint','risk_external']); sns.heatmap(h,center=0,cmap='RdBu_r',annot=True,fmt='.3f',ax=ax,cbar=False); ax.set_title(l); ax.set_xlabel(''); ax.set_ylabel('')
save(fig,'figure_04_role_theme_heatmaps.png')
# class-specific modality
q=d[d.group_type=='modality'].groupby(['learner','group','outcome_z']).probability_drop.mean().reset_index(); q=q[q.outcome_z>0]; fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True)
for ax,l in zip(axs,learners):
 p=q[q.learner==l].pivot(index='outcome_z',columns='group',values='probability_drop'); p.plot.bar(ax=ax,color=['#4C78A8','#F58518']); ax.set_title(l); ax.set_xlabel('Failure type'); ax.set_ylabel('Probability drop'); ax.set_xticklabels(['z1','z2','z3'],rotation=0); ax.legend(frameon=False)
save(fig,'figure_05_class_modality.png')
# additive cross-modal priority screen
for l in learners:
 f=z[(z.learner==l)&(z.group_type=='financial')].groupby('group').probability_drop.mean().clip(lower=0).nlargest(4); t=z[(z.learner==l)&(z.group_type=='role_theme')].groupby('group').probability_drop.mean().clip(lower=0).nlargest(4); score=pd.DataFrame((np.asarray(f)[:,None]/f.max()+np.asarray(t)[None,:]/t.max())/2,index=f.index,columns=t.index); fig,ax=plt.subplots(figsize=(7.4,3.8)); sns.heatmap(score,annot=True,fmt='.2f',cmap='YlGnBu',ax=ax); ax.set_title(f'{l}: cross-modal joint-priority score'); ax.set_xlabel('Text role-theme'); ax.set_ylabel('Financial variable'); save(fig,f'figure_06_cross_modal_{l.lower()}.png')
print(FIG)

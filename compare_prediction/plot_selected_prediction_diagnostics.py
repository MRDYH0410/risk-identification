# -*- coding: utf-8 -*-
"""MS2-style diagnostics for selected Model C learners using outer-validation probabilities."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score, roc_curve, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'compare_prediction'/'output'/'selected_prediction_diagnostics'/'predictions.csv'
OUT=ROOT/'compare_prediction'/'output'/'selected_prediction_diagnostics'/'figures'; OUT.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(IN); d=d[d.feature_set.eq('Model_C')].copy()
order=['FinBERT_Logistic','Ensemble','FT_Transformer']
names={
 'FinBERT_Logistic':'TF-IDF/FinBERT Logistic',
 'Ensemble':'Ensemble',
 'FT_Transformer':'FT-Transformer',
}
colors={1:'#2A6F97',2:'#D97757',3:'#5B8E7D'}; plt.rcParams.update({'font.family':'Arial','font.size':9,'figure.dpi':180})
learner_colors={'FinBERT_Logistic':'#2A6F97','Ensemble':'#D97757','FT_Transformer':'#5B8E7D'}

def save(fig,name): fig.savefig(OUT/name,dpi=300,bbox_inches='tight',facecolor='white'); plt.close(fig)

# Confusion matrices normalized by true class; cell labels retain pooled counts and row percentages.
fig,axs=plt.subplots(1,3,figsize=(13.5,4.2))
for ax,L in zip(axs,order):
 s=d[d.learner.eq(L)]; cm=confusion_matrix(s.y_true,s.y_pred,labels=[1,2,3]); pct=cm/cm.sum(1,keepdims=True); ann=np.array([[f'{cm[i,j]}\n({pct[i,j]:.0%})' for j in range(3)] for i in range(3)])
 sns.heatmap(pct,annot=ann,fmt='',cmap='Blues',vmin=0,vmax=1,cbar=False,square=True,linewidths=1,linecolor='white',ax=ax,xticklabels=['Type 1','Type 2','Type 3'],yticklabels=['Type 1','Type 2','Type 3'])
 ax.set_title(names[L],fontweight='bold'); ax.set_xlabel('Predicted outcome'); ax.set_ylabel('Actual outcome')
fig.suptitle('Outer-validation confusion matrices for Model C',fontweight='bold',fontsize=13)
fig.subplots_adjust(bottom=.16,wspace=.25)
save(fig,'figure_03_confusion_selected.png')

# One-vs-rest precision-recall curves.
fig,axs=plt.subplots(1,3,figsize=(14.5,4.2),sharex=True,sharey=True)
for ax,L in zip(axs,order):
 s=d[d.learner.eq(L)]
 for z in [1,2,3]:
  y=(s.y_true==z).astype(int); score=s[f'prob_z{z}']; p,r,_=precision_recall_curve(y,score); ap=average_precision_score(y,score); ax.plot(r,p,lw=2,color=colors[z],label=f'Type {z} (AP={ap:.3f})')
 ax.set_title(names[L],fontweight='bold'); ax.set_xlabel('Recall'); ax.grid(color='#E4EBF0'); ax.legend(frameon=False,fontsize=8); ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Precision'); fig.suptitle('One-versus-rest precision-recall curves',fontweight='bold',fontsize=13); save(fig,'figure_04_precision_recall_selected.png')

# One-vs-rest ROC curves.
fig,axs=plt.subplots(1,3,figsize=(14.5,4.2),sharex=True,sharey=True)
for ax,L in zip(axs,order):
 s=d[d.learner.eq(L)]
 for z in [1,2,3]:
  y=(s.y_true==z).astype(int); score=s[f'prob_z{z}']; fpr,tpr,_=roc_curve(y,score); auc=roc_auc_score(y,score); ax.plot(fpr,tpr,lw=2,color=colors[z],label=f'Type {z} (AUC={auc:.3f})')
 ax.plot([0,1],[0,1],'--',color='#9AA5B1',lw=1); ax.set_title(names[L],fontweight='bold'); ax.set_xlabel('False-positive rate'); ax.grid(color='#E4EBF0'); ax.legend(frameon=False,fontsize=8); ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('True-positive rate'); fig.suptitle('One-versus-rest ROC curves',fontweight='bold',fontsize=13); save(fig,'figure_05_roc_selected.png')

# Probability assigned to the true class.
fig,axs=plt.subplots(1,3,figsize=(14.5,4.2),sharex=True,sharey=True)
bins=np.linspace(0,1,16)
for ax,L in zip(axs,order):
 s=d[d.learner.eq(L)]; ax.hist(s.prob_true,bins=bins,density=True,color=learner_colors[L],alpha=.78,edgecolor='white'); ax.axvline(s.prob_true.median(),color='#263238',ls='--',lw=1.4,label=f'Median={s.prob_true.median():.2f}'); ax.set_title(names[L],fontweight='bold'); ax.set_xlabel('Probability assigned to actual outcome'); ax.grid(axis='y',color='#E4EBF0'); ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Density'); fig.suptitle('Confidence in the realized failure path',fontweight='bold',fontsize=13); save(fig,'figure_06_true_probability_histograms.png')

# Violin confidence by outcome and learner.
plot=d.copy(); plot['Learner']=plot.learner.map(names); plot['Outcome']=plot.y_true.map({1:'Type 1',2:'Type 2',3:'Type 3'})
fig,ax=plt.subplots(figsize=(10.5,5.2)); sns.violinplot(data=plot,x='Outcome',y='prob_true',order=['Type 1','Type 2','Type 3'],hue='Learner',hue_order=[names[x] for x in order],palette=[learner_colors[x] for x in order],cut=0,inner='quartile',density_norm='width',linewidth=1,ax=ax); ax.set_ylabel('Probability assigned to actual outcome'); ax.set_xlabel(''); ax.set_ylim(0,1); ax.grid(axis='y',color='#E4EBF0'); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01)); fig.suptitle('Outcome-specific confidence distributions',fontweight='bold',fontsize=13,y=.98); fig.subplots_adjust(top=.82); save(fig,'figure_07_true_probability_violins.png')
print(OUT)

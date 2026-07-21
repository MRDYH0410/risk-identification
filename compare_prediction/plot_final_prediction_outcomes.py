# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'compare_prediction'/'output'/'final_six_models'/'metrics_by_split.csv'
OUT=ROOT/'compare_prediction'/'output'/'final_six_models'/'figures'
OUT.mkdir(parents=True,exist_ok=True)
ORDER=['TFIDF_Logistic','LightGBM','XGBoost','Ensemble','MLP','FT_Transformer']
LABEL=['TF-IDF Logistic','LightGBM','XGBoost','Ensemble','MLP','FT-Transformer']
FS=['Model_A','Model_B','Model_C']; COLORS=['#4C78A8','#F58518','#54A24B']
sns.set_theme(style='whitegrid',font_scale=.9); d=pd.read_csv(IN)

def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/f'{name}.png',dpi=240,bbox_inches='tight'); fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)

g=d.groupby(['feature_set','learner']).accuracy.agg(['mean','std']); x=np.arange(len(ORDER)); w=.24
fig,ax=plt.subplots(figsize=(9,4.8))
for j,fs in enumerate(FS):
    vals=[g.loc[(fs,l),'mean'] for l in ORDER]; err=[g.loc[(fs,l),'std'] for l in ORDER]
    ax.bar(x+(j-1)*w,vals,w,yerr=err,capsize=3,label=fs.replace('_',' '),color=COLORS[j])
ax.set_xticks(x,LABEL); ax.set_ylim(0.3,1.0); ax.set_ylabel('Validation accuracy'); ax.set_title('Overall performance across six prediction models'); ax.legend(ncol=3,frameon=False)
save(fig,'figure_1_overall_accuracy')

piv=d.pivot_table(index=['split_id','learner'],columns='feature_set',values='accuracy').reset_index(); rows=[]
for learner in ORDER:
    z=piv[piv.learner==learner]; rows.append([learner,(z.Model_C-z.Model_A).mean(),(z.Model_C-z.Model_B).mean()])
r=pd.DataFrame(rows,columns=['learner','C_minus_A','C_minus_B']); fig,ax=plt.subplots(figsize=(8.7,4.6)); w=.34
ax.bar(x-w/2,r.C_minus_A,w,label='Combined − Financial',color='#4C78A8'); ax.bar(x+w/2,r.C_minus_B,w,label='Combined − Textual',color='#E45756'); ax.axhline(0,color='black',lw=.8)
ax.set_xticks(x,LABEL); ax.set_ylabel('Mean accuracy difference'); ax.set_title('Incremental value of the combined information set'); ax.legend(frameon=False)
save(fig,'figure_2_combined_incremental_accuracy')

z=d[d.learner=='XGBoost'].groupby('feature_set')[[f'recall_z{i}' for i in (1,2,3)]].mean().reindex(FS)
z.index=['Financial','Textual','Combined']; z.columns=['z1 Acquisition/Merger','z2 Bankruptcy','z3 Liquidation']
fig,ax=plt.subplots(figsize=(7.8,3.8)); sns.heatmap(z,annot=True,fmt='.3f',vmin=0,vmax=1,cmap='Blues',linewidths=.5,cbar_kws={'label':'Recall'},ax=ax)
ax.set_title('Class-specific recall under XGBoost'); ax.set_xlabel('Outcome class'); ax.set_ylabel('Information set')
save(fig,'figure_3_xgboost_class_recall')
print(OUT)

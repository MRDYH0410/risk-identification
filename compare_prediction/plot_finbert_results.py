from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt,seaborn as sns
ROOT=Path(__file__).resolve().parents[1]; IN=ROOT/'compare_prediction'/'output'/'finbert_semantic_final'/'metrics_by_split.csv'; OUT=IN.parent/'figures'; OUT.mkdir(exist_ok=True)
d=pd.read_csv(IN); order=['FinBERT_Logistic','LightGBM','XGBoost','Ensemble','FT_Transformer']; labels=['TF-IDF/FinBERT\nLogistic','LightGBM','XGBoost','Ensemble','FT-Transformer']; fs=['Model_A','Model_B','Model_C']; colors=['#4C78A8','#F58518','#54A24B']; g=d.groupby(['feature_set','learner']).accuracy.agg(['mean','std']); x=np.arange(len(order)); w=.24; sns.set_theme(style='whitegrid')
fig,ax=plt.subplots(figsize=(9,4.8))
for j,s in enumerate(fs): ax.bar(x+(j-1)*w,[g.loc[(s,l),'mean'] for l in order],w,yerr=[g.loc[(s,l),'std'] for l in order],capsize=3,color=colors[j],label=s.replace('_',' '))
ax.set_xticks(x,labels); ax.set_ylim(.3,1); ax.set_ylabel('Validation accuracy'); ax.set_title('FinBERT-enhanced comparison across five prediction models'); ax.legend(frameon=False,ncol=3); fig.tight_layout(); fig.savefig(OUT/'figure_prediction_accuracy.png',dpi=240); plt.close(fig)
p=d.pivot_table(index=['split_id','learner'],columns='feature_set',values='accuracy').reset_index(); vals=[]
for l in order:
 z=p[p.learner==l]; vals.append([(z.Model_C-z.Model_A).mean(),(z.Model_C-z.Model_B).mean()])
fig,ax=plt.subplots(figsize=(8.8,4.6)); v=np.array(vals); ax.bar(x-.17,v[:,0],.34,label='Combined - Financial'); ax.bar(x+.17,v[:,1],.34,label='Combined - Textual',color='#E45756'); ax.axhline(0,color='black',lw=.8); ax.set_xticks(x,labels); ax.set_ylabel('Mean accuracy difference'); ax.set_title('Incremental value of the combined information set'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/'figure_combined_increment.png',dpi=240); plt.close(fig)
print(OUT)

# -*- coding: utf-8 -*-
"""Direct out-of-fold occlusion/permutation attribution for Model C.

Learners: TF-IDF Logistic, fixed 50/50 LightGBM-XGBoost Ensemble, and MLP.
All transformations are fitted in each training fold. Importance is the change
in true-class probability and multiclass log loss after a validation-only
perturbation. No outcome label is used to choose features or tune weights.
"""
from __future__ import annotations
import json, re, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from compare_prediction.common import load_prepared_table, load_splits, split_ids_for

ROOT=Path(__file__).resolve().parents[2]
SENT=ROOT/'identification'/'output'/'sentences_scored_llm_ctx.csv'
OUT=ROOT/'compare_prediction'/'output'/'explain_three_learners'; OUT.mkdir(parents=True,exist_ok=True)
ROLES=['Analyst','CEO','CFO','CIO','COO','CTO','Chair','EVP','Head','IR','Operator','President','SVP','VP']
THEMES=['risk_constraint','risk_external','risk_legal','risk_uncertainty']
LABELS=np.array([1,2,3])

def clean_text(name,text):
    text=re.sub(re.escape(str(name)),' ',str(text),flags=re.I)
    text=re.sub(r'\b(?:q[1-4]|fy)\s*\d{2,4}\b|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b',' ',text,flags=re.I)
    text=re.sub(r'\b(?:earnings|conference)\s+call\b',' ',text,flags=re.I)
    return re.sub(r'\s+',' ',text).strip()

def load_sentence_blocks():
    use=['company_id','source_type','text','speaker_role','llm_pred_bucket','sc_near_risk_ratio','llm_pred_prob']
    d=pd.read_csv(SENT,usecols=use,low_memory=False); d.text=d.text.fillna('').astype(str).str.replace(r'\s+',' ',regex=True)
    d['salience']=pd.to_numeric(d.sc_near_risk_ratio,errors='coerce').fillna(0)+pd.to_numeric(d.llm_pred_prob,errors='coerce').fillna(0)
    d['_ord']=np.arange(len(d)); d=(d.sort_values(['company_id','source_type','salience'],ascending=[True,True,False]).groupby(['company_id','source_type'],as_index=False).head(1500).sort_values('_ord'))
    blocks={}
    for key,g in d.groupby(['company_id','source_type'],sort=False):
        blocks[(str(key[0]),str(key[1]))]=list(zip(g.text.astype(str),g.speaker_role.astype(str),g.llm_pred_bucket.astype(str)))
    return blocks

def docs_for(rows,blocks,kind=None,value=None):
    out=[]
    for _,r in rows.iterrows():
        items=blocks.get((str(r.text_company_id),str(r.source_type)),[])
        if kind=='role': items=[x for x in items if x[1]!=value]
        elif kind=='theme': items=[x for x in items if x[2]!=value]
        elif kind=='pair':
            role,theme=value; items=[x for x in items if not (x[1]==role and x[2]==theme)]
        out.append(clean_text(r.text_company_id,' '.join(x[0] for x in items)))
    return out

def true_prob(p,y): return p[np.arange(len(y)),y-1]
def record(rows,sid,learner,group_type,group,y,base,pert):
    for z in [0,1,2,3]:
        m=np.ones(len(y),bool) if z==0 else y==z
        if not m.any(): continue
        rows.append({'split_id':sid,'learner':learner,'group_type':group_type,'group':group,'outcome_z':z,'n':int(m.sum()),
          'probability_drop':float((true_prob(base,y)-true_prob(pert,y))[m].mean()),
          'logloss_increase':float(log_loss(y[m],pert[m],labels=LABELS)-log_loss(y[m],base[m],labels=LABELS))})

def predict_all(models,tmat,fmat,svd):
    ts=svd.transform(tmat); dense=np.hstack([ts,fmat]); sparse=hstack([tmat,csr_matrix(fmat)],format='csr')
    return {'TFIDF_Logistic':models['log'].predict_proba(sparse),
            'Ensemble':.5*models['lgb'].predict_proba(dense)+.5*models['xgb'].predict_proba(dense),
            'MLP':models['mlp'].predict_proba(dense)}

def main():
    blocks=load_sentence_blocks(); base=load_prepared_table('Model_C').set_index('comparison_id',drop=False); fin=sorted(c for c in base if c.startswith('fin__'))
    splits=load_splits(); rows=[]; split_ids=sorted(splits.split_id.unique()); maxs=int(os.environ.get('MAX_SPLITS','0')); split_ids=split_ids[:maxs] if maxs else split_ids
    for sid in split_ids:
        ti,vi=split_ids_for(splits,int(sid)); tr,va=base.loc[ti],base.loc[vi]; y=tr.outcome_z.to_numpy(int); yv=va.outcome_z.to_numpy(int)
        trdoc=docs_for(tr,blocks); vadoc=docs_for(va,blocks)
        vec=TfidfVectorizer(strip_accents='unicode',ngram_range=(1,2),min_df=2,max_df=.98,max_features=20000,sublinear_tf=True,dtype=np.float32)
        tt=vec.fit_transform(trdoc); vt=vec.transform(vadoc); imp=SimpleImputer(strategy='median'); sc=StandardScaler(); f=sc.fit_transform(imp.fit_transform(tr[fin])); fv=sc.transform(imp.transform(va[fin]))
        svd=TruncatedSVD(n_components=16,n_iter=2,random_state=42+sid); tts=svd.fit_transform(tt); vts=svd.transform(vt); xd=np.hstack([tts,f]); xvd=np.hstack([vts,fv]); xs=hstack([tt,csr_matrix(f)],format='csr')
        sw=compute_sample_weight('balanced',y)
        models={
          'log':LogisticRegression(C=1,max_iter=1500,solver='lbfgs',class_weight='balanced').fit(xs,y),
          'lgb':LGBMClassifier(objective='multiclass',num_class=3,n_estimators=120,learning_rate=.05,num_leaves=15,min_child_samples=5,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=.5,verbosity=-1,random_state=42+sid,n_jobs=1).fit(xd,y,sample_weight=sw),
          'xgb':XGBClassifier(objective='multi:softprob',num_class=3,n_estimators=120,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=1,eval_metric='mlogloss',random_state=42+sid,n_jobs=1).fit(xd,y-1,sample_weight=sw),
          'mlp':MLPClassifier(hidden_layer_sizes=(64,32),activation='relu',alpha=1e-4,batch_size=16,learning_rate_init=1e-3,max_iter=80,early_stopping=True,validation_fraction=.2,n_iter_no_change=10,random_state=42+sid).fit(xd,y)}
        baseline=predict_all(models,vt,fv,svd)
        rng=np.random.default_rng(1000+sid)
        for j,c in enumerate(fin):
            fp=fv.copy(); fp[:,j]=fp[rng.permutation(len(fp)),j]; pp=predict_all(models,vt,fp,svd)
            for learner in baseline: record(rows,sid,learner,'financial',c.replace('fin__',''),yv,baseline[learner],pp[learner])
        groups=[('role',r) for r in ROLES]+[('theme',t) for t in THEMES]+[('role_theme',(r,t)) for r in ROLES for t in THEMES]
        for kind,value in groups:
            md=vec.transform(docs_for(va,blocks,kind,value)); pp=predict_all(models,md,fv,svd); label='|'.join(value) if isinstance(value,tuple) else value
            for learner in baseline: record(rows,sid,learner,kind,label,yv,baseline[learner],pp[learner])
        print('split',sid,'complete',flush=True)
    detail=pd.DataFrame(rows); detail.to_csv(OUT/'importance_by_split.csv',index=False,encoding='utf-8-sig')
    summary=(detail.groupby(['learner','group_type','group','outcome_z'])[['probability_drop','logloss_increase']].agg(['mean','std']).reset_index())
    summary.to_csv(OUT/'importance_summary.csv',index=False,encoding='utf-8-sig')
    (OUT/'run_summary.json').write_text(json.dumps({'splits':len(split_ids),'learners':['TFIDF_Logistic','Ensemble','MLP'],'ensemble_weights':[.5,.5],'attribution':'validation-only text occlusion and financial permutation','outer_label_tuning':False},indent=2),encoding='utf-8')
if __name__=='__main__': main()

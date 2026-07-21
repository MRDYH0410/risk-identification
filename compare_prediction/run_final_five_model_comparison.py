# -*- coding: utf-8 -*-
"""Final 3 feature sets x 6 learners, using the same 30 outer splits."""
from __future__ import annotations
import json, random, os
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from compare_prediction.common import load_prepared_table, load_splits, split_ids_for
from compare_prediction.tfidf_text_features import build_documents

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'compare_prediction'/'output'/'final_six_models'
LABELS=[1,2,3]
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

class FTTransformer(nn.Module):
    def __init__(self,n_features,d=16):
        super().__init__(); self.w=nn.Parameter(torch.randn(n_features,d)*.02); self.b=nn.Parameter(torch.zeros(n_features,d))
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=32,dropout=.20,activation='gelu',batch_first=True)
        self.enc=nn.TransformerEncoder(layer,num_layers=1); self.head=nn.Linear(d,3)
    def forward(self,x): return self.head(self.enc(x.unsqueeze(-1)*self.w+self.b).mean(1))

def seed_all(seed):
    seed=int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def fit_ft(x,y,xv,seed,epochs=10):
    seed=int(seed); seed_all(seed); model=FTTransformer(x.shape[1]); counts=np.bincount(y-1,minlength=3); weights=len(y)/(3*np.maximum(counts,1))
    lossfn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32)); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    ds=TensorDataset(torch.tensor(x,dtype=torch.float32),torch.tensor(y-1,dtype=torch.long)); gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(ds,batch_size=16,shuffle=True,generator=gen)
    model.train()
    for _ in range(epochs):
        for xb,yb in loader:
            opt.zero_grad(); loss=lossfn(model(xb),yb); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    model.eval()
    with torch.no_grad(): return torch.softmax(model(torch.tensor(xv,dtype=torch.float32)),1).numpy()

def metrics(y,pred):
    rec=recall_score(y,pred,labels=LABELS,average=None,zero_division=0); pre=precision_score(y,pred,labels=LABELS,average=None,zero_division=0); f=f1_score(y,pred,labels=LABELS,average=None,zero_division=0)
    return {'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=LABELS,average='macro',zero_division=0),
            **{f'recall_z{i+1}':rec[i] for i in range(3)},**{f'precision_z{i+1}':pre[i] for i in range(3)},**{f'f1_z{i+1}':f[i] for i in range(3)}}

def main():
    OUT.mkdir(parents=True,exist_ok=True); base=load_prepared_table('Model_C').merge(build_documents(),on=['text_company_id','source_type'],how='left'); base.document=base.document.fillna(''); base=base.set_index('comparison_id',drop=False)
    fin=sorted(c for c in base if c.startswith('fin__')); splits=load_splits(); rows=[]; preds=[]
    split_ids=sorted(splits.split_id.unique()); max_splits=int(os.environ.get('MAX_SPLITS','0')); split_ids=split_ids[:max_splits] if max_splits else split_ids
    for sid in split_ids:
        train_ids,val_ids=split_ids_for(splits,int(sid)); tr,va=base.loc[train_ids],base.loc[val_ids]; y=tr.outcome_z.to_numpy(int); yv=va.outcome_z.to_numpy(int)
        vec=TfidfVectorizer(strip_accents='unicode',ngram_range=(1,2),min_df=2,max_df=.98,max_features=20000,sublinear_tf=True,dtype=np.float32)
        t=vec.fit_transform(tr.document); tv=vec.transform(va.document); imp=SimpleImputer(strategy='median'); sc=StandardScaler(); f=sc.fit_transform(imp.fit_transform(tr[fin])); fv=sc.transform(imp.transform(va[fin]))
        sparse={'Model_A':(csr_matrix(f),csr_matrix(fv)),'Model_B':(t,tv),'Model_C':(hstack([t,csr_matrix(f)],format='csr'),hstack([tv,csr_matrix(fv)],format='csr'))}
        svd=TruncatedSVD(n_components=16,n_iter=2,random_state=42+sid); ts=svd.fit_transform(t); tvs=svd.transform(tv)
        dense={'Model_A':(f,fv),'Model_B':(ts,tvs),'Model_C':(np.hstack([ts,f]),np.hstack([tvs,fv]))}
        for fs in ['Model_A','Model_B','Model_C']:
            learner_probs={}
            a,av=sparse[fs]; log=LogisticRegression(C=1,max_iter=1500,solver='lbfgs',class_weight='balanced').fit(a,y); learner_probs['TFIDF_Logistic']=log.predict_proba(av)
            x,xv=dense[fs]; sw=compute_sample_weight('balanced',y)
            lgb=LGBMClassifier(objective='multiclass',num_class=3,n_estimators=120,learning_rate=.05,num_leaves=15,min_child_samples=5,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=.5,verbosity=-1,random_state=42+sid,n_jobs=1).fit(x,y,sample_weight=sw); learner_probs['LightGBM']=lgb.predict_proba(xv)
            xgb=XGBClassifier(objective='multi:softprob',num_class=3,n_estimators=120,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=1,eval_metric='mlogloss',random_state=42+sid,n_jobs=1).fit(x,y-1,sample_weight=sw); learner_probs['XGBoost']=xgb.predict_proba(xv)
            # Fixed 50/50 probability average; no outer-validation label is used to tune the weight.
            learner_probs['Ensemble']=.5*learner_probs['LightGBM']+.5*learner_probs['XGBoost']
            mlp=MLPClassifier(hidden_layer_sizes=(64,32),activation='relu',alpha=1e-4,batch_size=16,learning_rate_init=1e-3,max_iter=80,early_stopping=True,validation_fraction=.2,n_iter_no_change=10,random_state=42+sid).fit(x,y); learner_probs['MLP']=mlp.predict_proba(xv)
            learner_probs['FT_Transformer']=fit_ft(x.astype(np.float32),y,xv.astype(np.float32),42+sid)
            for learner,proba in learner_probs.items():
                pred=proba.argmax(1)+1; row={'split_id':sid,'feature_set':fs,'learner':learner,'n_train':len(y),'n_val':len(yv)}; row.update(metrics(yv,pred)); rows.append(row)
                preds.extend({'split_id':sid,'comparison_id':cid,'feature_set':fs,'learner':learner,'y_true':int(yy),'y_pred':int(pp)} for cid,yy,pp in zip(val_ids,yv,pred))
        print('split',sid,'complete',flush=True)
    m=pd.DataFrame(rows); measures=['accuracy','macro_f1']+[f'{k}_z{i}' for k in ['recall','precision','f1'] for i in LABELS]; s=m.groupby(['feature_set','learner'])[measures].agg(['mean','std']).reset_index()
    m.to_csv(OUT/'metrics_by_split.csv',index=False,encoding='utf-8-sig'); s.to_csv(OUT/'metrics_summary.csv',index=False,encoding='utf-8-sig'); pd.DataFrame(preds).to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    (OUT/'run_summary.json').write_text(json.dumps({'splits':len(split_ids),'train_per_split':120,'validation_per_split':30,'text_svd_components_for_non_logistic':16,'ensemble_weights':{'LightGBM':.5,'XGBoost':.5},'ft_epochs_fixed':10,'outer_label_tuning':False},indent=2),encoding='utf-8')
    print(s[['feature_set','learner','accuracy','macro_f1']].to_string(index=False))
if __name__=='__main__': main()

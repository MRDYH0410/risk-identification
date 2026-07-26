# -*- coding: utf-8 -*-
"""Final 3 information sets x 5 learners using label-free FinBERT semantics."""
from __future__ import annotations
import json, os, random
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,recall_score,precision_score
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from compare_prediction.common import load_prepared_table,load_splits,split_ids_for
from compare_prediction.tfidf_text_features import build_documents

ROOT=Path(__file__).resolve().parents[1]
DIAGNOSTIC_ONLY=os.environ.get('DIAGNOSTIC_ONLY','0')=='1'
OUT=ROOT/'compare_prediction'/'output'/('selected_prediction_diagnostics' if DIAGNOSTIC_ONLY else 'finbert_semantic_final')
OUT.mkdir(parents=True,exist_ok=True); LABELS=[1,2,3]
torch.set_num_threads(1); torch.set_num_interop_threads(1)
class FT(nn.Module):
 def __init__(self,n,d=16):
  super().__init__(); self.w=nn.Parameter(torch.randn(n,d)*.02); self.b=nn.Parameter(torch.zeros(n,d)); self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,32,.2,'gelu',batch_first=True),1); self.head=nn.Linear(d,3)
 def forward(self,x): return self.head(self.enc(x.unsqueeze(-1)*self.w+self.b).mean(1))
def fit_ft(x,y,xv,seed):
 seed=int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); m=FT(x.shape[1]); c=np.bincount(y-1,minlength=3); lf=nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(3*np.maximum(c,1)),dtype=torch.float32)); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4); gen=torch.Generator().manual_seed(seed); dl=DataLoader(TensorDataset(torch.tensor(x,dtype=torch.float32),torch.tensor(y-1,dtype=torch.long)),16,shuffle=True,generator=gen)
 m.train()
 for _ in range(10):
  for xb,yb in dl: opt.zero_grad(); loss=lf(m(xb),yb); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
 m.eval()
 with torch.no_grad(): return torch.softmax(m(torch.tensor(xv,dtype=torch.float32)),1).numpy()
def met(y,p):
 r=recall_score(y,p,labels=LABELS,average=None,zero_division=0); q=precision_score(y,p,labels=LABELS,average=None,zero_division=0); f=f1_score(y,p,labels=LABELS,average=None,zero_division=0)
 return {'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),**{f'recall_z{i+1}':r[i] for i in range(3)},**{f'precision_z{i+1}':q[i] for i in range(3)},**{f'f1_z{i+1}':f[i] for i in range(3)}}
def main():
 b=load_prepared_table('Model_C'); emb=pd.read_csv(ROOT/'identification'/'output'/'company_finbert_embeddings.csv'); a=pd.read_csv(ROOT/'identification'/'output'/'a_mij__sentence_ctx_finbert.csv'); a['key']='amij__'+a.role.astype(str)+'__'+a.risk_bucket.astype(str); ap=a.pivot_table(index=['company_id','source_type'],columns='key',values='a_mij',fill_value=0).reset_index().rename(columns={'company_id':'text_company_id'})
 b=b.merge(emb,on=['text_company_id','source_type'],how='inner').merge(ap,on=['text_company_id','source_type'],how='left').merge(build_documents(),on=['text_company_id','source_type'],how='left').set_index('comparison_id',drop=False); b.document=b.document.fillna(''); fin=sorted(c for c in b if c.startswith('fin__')); ec=sorted(c for c in b if c.startswith('finbert__')); ac=sorted(c for c in b if c.startswith('amij__')); splits=load_splits(); rows=[]; preds=[]
 ids=sorted(splits.split_id.unique()); mx=int(os.environ.get('MAX_SPLITS','0')); ids=ids[:mx] if mx else ids
 for sid in ids:
  ti,vi=split_ids_for(splits,sid); tr,va=b.loc[ti],b.loc[vi]; y=tr.outcome_z.to_numpy(int); yv=va.outcome_z.to_numpy(int)
  fi=SimpleImputer(strategy='median'); fs=StandardScaler(); f=fs.fit_transform(fi.fit_transform(tr[fin])); fv=fs.transform(fi.transform(va[fin])); ei=SimpleImputer(strategy='median'); er=ei.fit_transform(tr[ec]); erv=ei.transform(va[ec]); pca=PCA(n_components=24,whiten=True,random_state=42+sid).fit(er); e=pca.transform(er); ev=pca.transform(erv); asi=SimpleImputer(strategy='constant',fill_value=0); ass=StandardScaler(); aa=ass.fit_transform(asi.fit_transform(tr[ac])); aav=ass.transform(asi.transform(va[ac])); sem=np.hstack([e,aa]); semv=np.hstack([ev,aav]); vec=TfidfVectorizer(strip_accents='unicode',ngram_range=(1,2),min_df=2,max_df=.98,max_features=20000,sublinear_tf=True,dtype=np.float32); tt=vec.fit_transform(tr.document); vt=vec.transform(va.document); sv=PCA(n_components=16,whiten=True,random_state=142+sid); ts=sv.fit_transform(tt.toarray()); tvs=sv.transform(vt.toarray()); dense={'Model_A':(f,fv),'Model_B':(np.hstack([ts,sem]),np.hstack([tvs,semv])),'Model_C':(np.hstack([ts,sem,f]),np.hstack([tvs,semv,fv]))}; sparse={'Model_A':(csr_matrix(f),csr_matrix(fv)),'Model_B':(hstack([tt,csr_matrix(sem)]),hstack([vt,csr_matrix(semv)])),'Model_C':(hstack([tt,csr_matrix(sem),csr_matrix(f)]),hstack([vt,csr_matrix(semv),csr_matrix(fv)]))}
  for st,(x,xv) in dense.items():
   sw=compute_sample_weight('balanced',y); prob={}; sx,sxv=sparse[st]; prob['FinBERT_Logistic']=LogisticRegression(C=.5,max_iter=2000,class_weight='balanced').fit(sx,y).predict_proba(sxv); l=LGBMClassifier(objective='multiclass',num_class=3,n_estimators=120,learning_rate=.05,num_leaves=15,min_child_samples=5,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=.5,verbosity=-1,random_state=42+sid,n_jobs=1).fit(x,y,sample_weight=sw); lp=l.predict_proba(xv); g=XGBClassifier(objective='multi:softprob',num_class=3,n_estimators=120,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=1,eval_metric='mlogloss',random_state=42+sid,n_jobs=1).fit(x,y-1,sample_weight=sw); gp=g.predict_proba(xv); prob['Ensemble']=.5*lp+.5*gp
   # The focal diagnostic set contains one linear learner, the fixed tree
   # ensemble, and the deep-learning FT-Transformer.  LightGBM and XGBoost are
   # retained only in the full five-learner comparison.
   prob['FT_Transformer']=fit_ft(x.astype('float32'),y,xv.astype('float32'),42+sid)
   if not DIAGNOSTIC_ONLY:
    prob['LightGBM']=lp; prob['XGBoost']=gp
   for learner,pr in prob.items():
    pp=pr.argmax(1)+1; z={'split_id':sid,'feature_set':st,'learner':learner,'n_train':len(y),'n_val':len(yv)}; z.update(met(yv,pp)); rows.append(z); preds.extend({'split_id':sid,'comparison_id':i,'feature_set':st,'learner':learner,'y_true':int(yy),'y_pred':int(py),'prob_z1':float(pv[0]),'prob_z2':float(pv[1]),'prob_z3':float(pv[2]),'prob_true':float(pv[int(yy)-1])} for i,yy,py,pv in zip(vi,yv,pp,pr))
  print('split',sid,'complete',flush=True)
 d=pd.DataFrame(rows); measures=['accuracy','macro_f1']+[f'{q}_z{i}' for q in ['recall','precision','f1'] for i in LABELS]; s=d.groupby(['feature_set','learner'])[measures].agg(['mean','std']).reset_index(); d.to_csv(OUT/'metrics_by_split.csv',index=False,encoding='utf-8-sig'); s.to_csv(OUT/'metrics_summary.csv',index=False,encoding='utf-8-sig'); pd.DataFrame(preds).to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
 learners=(['FinBERT_Logistic','Ensemble','FT_Transformer'] if DIAGNOSTIC_ONLY else ['FinBERT_Logistic','LightGBM','XGBoost','Ensemble','FT_Transformer'])
 (OUT/'run_summary.json').write_text(json.dumps({'splits':len(ids),'learners':learners,'selected_diagnostics_only':DIAGNOSTIC_ONLY,'prediction_probabilities_saved':True,'finbert_pca_components':24,'a_mij_features':len(ac),'embedding_features':len(ec),'outer_label_tuning':False},indent=2),encoding='utf-8'); print(s[['feature_set','learner','accuracy','macro_f1']].to_string(index=False))
if __name__=='__main__': main()

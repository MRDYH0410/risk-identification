# -*- coding: utf-8 -*-
"""Out-of-fold attribution for Model C under Logistic and fixed tree Ensemble."""
from __future__ import annotations
import json,re,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from compare_prediction.common import load_prepared_table,load_splits,split_ids_for

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'compare_prediction'/'output'/'attribution_two_learners'; OUT.mkdir(parents=True,exist_ok=True)
SENT=ROOT/'identification'/'output'/'sentences_scored_llm_ctx.csv'; EMB=ROOT/'identification'/'output'/'company_finbert_embeddings.csv'; AMIJ=ROOT/'identification'/'output'/'a_mij__sentence_ctx.csv'; LABELS=[1,2,3]
ROLES=['Analyst','Operator','President','CEO','CFO','CTO','IR','Chair']; THEMES=['risk_constraint','risk_external','risk_legal','risk_uncertainty']
def clean(name,x):
 x=re.sub(re.escape(str(name)),' ',str(x),flags=re.I); x=re.sub(r'\b(?:q[1-4]|fy)\s*\d{2,4}\b|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b',' ',x,flags=re.I); return re.sub(r'\s+',' ',x).strip()
def load_blocks():
 use=['company_id','source_type','text','speaker_role','llm_pred_bucket','sc_near_risk_ratio','llm_pred_prob']; d=pd.read_csv(SENT,usecols=use,low_memory=False); d.text=d.text.fillna('').astype(str); d['_sal']=pd.to_numeric(d.sc_near_risk_ratio,errors='coerce').fillna(0)+pd.to_numeric(d.llm_pred_prob,errors='coerce').fillna(0); d['_ord']=np.arange(len(d)); top=(d.sort_values(['company_id','source_type','_sal'],ascending=[True,True,False]).groupby(['company_id','source_type'],as_index=False).head(1500).sort_values('_ord')); return {(str(a),str(b)):list(zip(g.text.astype(str),g.speaker_role.astype(str),g.llm_pred_bucket.astype(str))) for (a,b),g in top.groupby(['company_id','source_type'],sort=False)}
def docs(rows,blocks,kind=None,val=None):
 out=[]
 for _,r in rows.iterrows():
  z=blocks.get((str(r.text_company_id),str(r.source_type)),[])
  if kind=='role': z=[x for x in z if x[1]!=val]
  elif kind=='theme': z=[x for x in z if x[2]!=val]
  elif kind=='role_theme': z=[x for x in z if not(x[1]==val[0] and x[2]==val[1])]
  out.append(clean(r.text_company_id,' '.join(x[0] for x in z)))
 return out
def predict(models,tt,sem,f):
 dense=np.hstack([models['sv'].transform(tt.toarray()),models['ep'].transform(sem[:,:3840]),models['as'].transform(sem[:,3840:]),f]); sparse=hstack([tt,csr_matrix(dense[:,16:])],format='csr')
 return {'Logistic':models['log'].predict_proba(sparse),'Ensemble':.5*models['lgb'].predict_proba(dense)+.5*models['xgb'].predict_proba(dense)}
def add(rows,sid,learner,typ,name,y,b,p):
 for z in [0,1,2,3]:
  m=np.ones(len(y),bool) if z==0 else y==z
  rows.append({'split_id':sid,'learner':learner,'group_type':typ,'group':name,'outcome_z':z,'n':int(m.sum()),'probability_drop':float((b[np.arange(len(y)),y-1]-p[np.arange(len(y)),y-1])[m].mean()),'logloss_increase':float(log_loss(y[m],p[m],labels=LABELS)-log_loss(y[m],b[m],labels=LABELS))})
def main():
 blocks=load_blocks(); b=load_prepared_table('Model_C'); e=pd.read_csv(EMB); a=pd.read_csv(AMIJ); a['key']='amij__'+a.role.astype(str)+'__'+a.risk_bucket.astype(str); ap=a.pivot_table(index=['company_id','source_type'],columns='key',values='a_mij',fill_value=0).reset_index().rename(columns={'company_id':'text_company_id'}); b=b.merge(e,on=['text_company_id','source_type']).merge(ap,on=['text_company_id','source_type'],how='left').set_index('comparison_id',drop=False); fin=sorted(c for c in b if c.startswith('fin__')); ec=sorted(c for c in b if c.startswith('finbert__')); ac=sorted(c for c in b if c.startswith('amij__')); splits=load_splits(); partial=OUT/'importance_by_split.partial.csv'; old=pd.read_csv(partial) if partial.exists() else pd.DataFrame(); rows=old.to_dict('records') if len(old) else []
 ids=sorted(splits.split_id.unique()); mx=int(os.environ.get('MAX_SPLITS','0')); ids=ids[:mx] if mx else ids; done=set(old.split_id.unique()) if len(old) else set()
 for sid in [x for x in ids if x not in done]:
  ti,vi=split_ids_for(splits,int(sid)); tr,va=b.loc[ti],b.loc[vi]; y=tr.outcome_z.to_numpy(int); yv=va.outcome_z.to_numpy(int); vec=TfidfVectorizer(strip_accents='unicode',ngram_range=(1,2),min_df=2,max_df=.98,max_features=20000,sublinear_tf=True,dtype=np.float32); tt=vec.fit_transform(docs(tr,blocks)); vt=vec.transform(docs(va,blocks)); sv=PCA(16,whiten=True,random_state=142+sid).fit(tt.toarray()); fi=SimpleImputer(strategy='median'); fs=StandardScaler(); f=fs.fit_transform(fi.fit_transform(tr[fin])); fv=fs.transform(fi.transform(va[fin])); ei=SimpleImputer(strategy='median'); er=ei.fit_transform(tr[ec]); erv=ei.transform(va[ec]); ep=PCA(24,whiten=True,random_state=42+sid).fit(er); ai=SimpleImputer(strategy='constant',fill_value=0); ar=ai.fit_transform(tr[ac]); arv=ai.transform(va[ac]); ass=StandardScaler().fit(ar); sem=np.hstack([er,ar]); semv=np.hstack([erv,arv]); xd=np.hstack([sv.transform(tt.toarray()),ep.transform(er),ass.transform(ar),f]); xs=hstack([tt,csr_matrix(xd[:,16:])],format='csr'); sw=compute_sample_weight('balanced',y); models={'sv':sv,'ep':ep,'as':ass}; models['log']=LogisticRegression(C=.5,max_iter=2000,class_weight='balanced').fit(xs,y); models['lgb']=LGBMClassifier(objective='multiclass',num_class=3,n_estimators=120,learning_rate=.05,num_leaves=15,min_child_samples=5,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=.5,verbosity=-1,random_state=42+sid,n_jobs=1).fit(xd,y,sample_weight=sw); models['xgb']=XGBClassifier(objective='multi:softprob',num_class=3,n_estimators=120,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.9,reg_alpha=.1,reg_lambda=1,eval_metric='mlogloss',random_state=42+sid,n_jobs=1).fit(xd,y-1,sample_weight=sw); base=predict(models,vt,semv,fv); rng=np.random.default_rng(2000+sid)
  # modality ablation by coherent row permutation
  q=rng.permutation(len(yv)); pm=predict(models,vt[q],semv[q],fv)
  pf=predict(models,vt,semv,fv[q])
  for l in base: add(rows,sid,l,'modality','Textual',yv,base[l],pm[l]); add(rows,sid,l,'modality','Financial',yv,base[l],pf[l])
  for j,c in enumerate(fin):
   fp=fv.copy(); fp[:,j]=fp[rng.permutation(len(yv)),j]; pp=predict(models,vt,semv,fp)
   for l in base:add(rows,sid,l,'financial',c.replace('fin__',''),yv,base[l],pp[l])
  groups=[('role',x) for x in ROLES]+[('theme',x) for x in THEMES]+[('role_theme',(r,t)) for r in ROLES for t in THEMES]
  for typ,val in groups:
   av=arv.copy(); cols=[j for j,c in enumerate(ac) if (typ=='role' and f'amij__{val}__' in c) or (typ=='theme' and c.endswith('__'+val)) or (typ=='role_theme' and c==f'amij__{val[0]}__{val[1]}')]; av[:,cols]=0; sm=np.hstack([erv,av]); md=vec.transform(docs(va,blocks,typ,val)); pp=predict(models,md,sm,fv); name='|'.join(val) if isinstance(val,tuple) else val
   for l in base:add(rows,sid,l,typ,name,yv,base[l],pp[l])
  pd.DataFrame(rows).to_csv(OUT/'importance_by_split.partial.csv',index=False,encoding='utf-8-sig'); print('split',sid,'complete',flush=True)
 d=pd.DataFrame(rows); d.to_csv(OUT/'importance_by_split.csv',index=False,encoding='utf-8-sig'); s=d.groupby(['learner','group_type','group','outcome_z'])[['probability_drop','logloss_increase']].agg(['mean','std']).reset_index(); s.to_csv(OUT/'importance_summary.csv',index=False,encoding='utf-8-sig'); (OUT/'run_summary.json').write_text(json.dumps({'splits':len(ids),'learners':['Logistic','Ensemble'],'model':'Model_C','ensemble_weights':[.5,.5],'method':'outer-validation permutation/occlusion'},indent=2),encoding='utf-8')
if __name__=='__main__':main()

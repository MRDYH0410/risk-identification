# -*- coding: utf-8 -*-
"""FinBERT sentence re-encoding with backward-compatible s_mijk/a_mij outputs.

Only the most risk-salient sentences per firm are re-encoded. Remaining rows
retain their original label-free LLM probabilities. The output preserves all
legacy columns and adds auditable FinBERT fields. Company-level semantic
embeddings are exported separately for the prediction pipeline.
"""
from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'output'
SRC=OUT/'sentences_scored_llm_ctx.csv'; SENT_OUT=OUT/'sentences_scored_llm_ctx_finbert.csv'
AMIJ_OUT=OUT/'a_mij__sentence_ctx_finbert.csv'; EMB_OUT=OUT/'company_finbert_embeddings.csv'
MODEL=os.environ.get('FINBERT_MODEL','ProsusAI/finbert'); TOP=int(os.environ.get('FINBERT_TOP_PER_FIRM','96')); BATCH=int(os.environ.get('FINBERT_BATCH','32'))
THEMES=['risk_uncertainty','risk_legal','risk_constraint','risk_external']
DESCRIPTIONS=[
 'financial uncertainty, weak guidance, volatile outlook and unpredictable future results',
 'legal disputes, regulatory investigation, litigation, compliance and contractual risk',
 'internal operating constraints, liquidity shortage, debt covenant pressure and cash flow limitation',
 'external market shocks, counterparty withdrawal, demand decline, supply chain disruption and financing conditions']

def mean_pool(last,mask):
    mask=mask.unsqueeze(-1); return (last*mask).sum(1)/mask.sum(1).clamp(min=1)

def encode(texts,tok,model):
    out=[]; model.eval()
    with torch.inference_mode():
        for i in range(0,len(texts),BATCH):
            x=tok(texts[i:i+BATCH],padding=True,truncation=True,max_length=128,return_tensors='pt')
            z=mean_pool(model(**x).last_hidden_state,x['attention_mask']); z=torch.nn.functional.normalize(z,p=2,dim=1); out.append(z.cpu().numpy())
    return np.vstack(out).astype('float32')

def selection_fingerprint(d, chosen):
    """Hash the exact selected sentences so stale embeddings cannot be reused."""
    digest=hashlib.sha256()
    digest.update(f'{MODEL}|top={TOP}\n'.encode('utf-8'))
    cols=[c for c in ['company_id','source_type','doc_id','sent_idx','text'] if c in d.columns]
    for row in d.loc[chosen,cols].itertuples(index=False,name=None):
        digest.update(('\x1f'.join(map(str,row))+'\n').encode('utf-8'))
    return digest.hexdigest()

def main():
    d=pd.read_csv(SRC,low_memory=False); d['text']=d.text.fillna('').astype(str); d['_row']=np.arange(len(d))
    sal=pd.to_numeric(d.sc_near_risk_ratio,errors='coerce').fillna(0)+pd.to_numeric(d.llm_pred_prob,errors='coerce').fillna(0)
    chosen=(d.assign(_sal=sal).sort_values(['company_id','source_type','_sal'],ascending=[True,True,False]).groupby(['company_id','source_type'],as_index=False).head(TOP).index)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True); model=AutoModel.from_pretrained(MODEL,local_files_only=True)
    proto=encode(DESCRIPTIONS,tok,model)
    selected_sha256=selection_fingerprint(d,chosen)
    cache=OUT/f'finbert_sentence_embeddings_top{TOP}_{selected_sha256[:16]}.npz'
    if cache.exists():
        emb=np.load(cache)['emb']
        if len(emb)!=len(chosen):
            raise AssertionError(
                f'FinBERT cache row mismatch: cache={len(emb)}, selected={len(chosen)}'
            )
    else:
        emb=encode(d.loc[chosen,'text'].tolist(),tok,model); np.savez_compressed(cache,emb=emb)
    sim=emb@proto.T; sem=np.exp((sim-sim.max(1,keepdims=True))/0.08); sem/=sem.sum(1,keepdims=True)
    old=d.loc[chosen,['prob_'+x for x in THEMES]].apply(pd.to_numeric,errors='coerce').fillna(.25).to_numpy(float).copy(); old/=np.maximum(old.sum(1,keepdims=True),1e-9)
    blend=.70*sem+.30*old
    for j,t in enumerate(THEMES):
        d.loc[chosen,'prob_'+t]=blend[:,j]; d.loc[chosen,'finbert_prob_'+t]=sem[:,j]
    d['finbert_reencoded']=0; d.loc[chosen,'finbert_reencoded']=1
    d.loc[chosen,'llm_pred_bucket']=[THEMES[i] for i in blend.argmax(1)]; d.loc[chosen,'llm_pred_prob']=blend.max(1)
    # company embedding: salience-weighted mean plus four theme-weighted means
    meta=d.loc[chosen,['company_id','source_type']].reset_index(drop=True); rows=[]
    for (cid,src),ix in meta.groupby(['company_id','source_type']).groups.items():
        ii=np.asarray(list(ix)); e=emb[ii]; w=blend[ii]; vec=[e.mean(0)]
        for j in range(4): vec.append((e*w[:,j,None]).sum(0)/max(w[:,j].sum(),1e-9))
        v=np.concatenate(vec); rows.append({'text_company_id':cid,'source_type':src,**{f'finbert__{k:04d}':float(x) for k,x in enumerate(v)}})
    pd.DataFrame(rows).to_csv(EMB_OUT,index=False,encoding='utf-8-sig')
    # legacy a_mij shape from revised probabilities
    long=d.melt(id_vars=['company_id','speaker_role','source_type'],value_vars=['prob_'+x for x in THEMES],var_name='risk_bucket',value_name='prob')
    long.risk_bucket=long.risk_bucket.str.replace('prob_','',regex=False)
    a=long.groupby(['company_id','speaker_role','risk_bucket','source_type'],as_index=False).agg(sum_prob=('prob','sum'),N_sent=('prob','count')).rename(columns={'speaker_role':'role'})
    totals=a.groupby(['company_id','role','source_type']).sum_prob.transform('sum'); a['a_mij']=a.sum_prob/np.maximum(totals,1e-12)
    a[['company_id','role','risk_bucket','sum_prob','N_sent','a_mij','source_type']].to_csv(AMIJ_OUT,index=False,encoding='utf-8-sig')
    d.drop(columns=['_row']).to_csv(SENT_OUT,index=False,encoding='utf-8-sig')
    (OUT/'finbert_upgrade_summary.json').write_text(json.dumps({'model':MODEL,'top_sentences_per_firm':TOP,'reencoded_rows':int(len(chosen)),'total_rows':int(len(d)),'semantic_weight':.70,'legacy_llm_weight':.30,'embedding_dimensions':int(len(rows[0])-2),'selection_sha256':selected_sha256,'embedding_cache':str(cache)},indent=2),encoding='utf-8')
    print(SENT_OUT,AMIJ_OUT,EMB_OUT,sep='\n')
if __name__=='__main__': main()

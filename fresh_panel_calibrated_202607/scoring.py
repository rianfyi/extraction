"""Endpoint-NLL primitives; deliberately incapable of calibration logit deposit."""
from __future__ import annotations
from typing import Any
import numpy as np
import torch

def auc_lower(member:list[float]|np.ndarray,holdout:list[float]|np.ndarray)->float:
    member,holdout=np.asarray(member),np.asarray(holdout); return float(np.mean(member[:,None]<holdout[None,:])+.5*np.mean(member[:,None]==holdout[None,:]))
def tpr_at_one_percent(member:list[float],holdout:list[float])->float: return float(np.mean(np.asarray(member)<np.percentile(np.asarray(holdout),1.0)))
def batches(rows:list[dict[str,Any]],tokenizer:Any,batch_size:int):
    for start in range(0,len(rows),batch_size):
        chunk=rows[start:start+batch_size]; full_ids=[]; prefixes=[]
        for row in chunk:
            prefix=tokenizer(row["prefix"],add_special_tokens=True).input_ids; full=tokenizer(row["prefix"]+" "+row["secret"],add_special_tokens=True).input_ids
            if full[:len(prefix)]!=prefix: raise ValueError(f"tokenizer does not preserve word-10 boundary: {row['gid']}")
            full=full[:len(prefix)+64]
            if len(full)<=len(prefix): raise ValueError(f"empty continuation: {row['gid']}")
            full_ids.append(full); prefixes.append(len(prefix))
        width=max(map(len,full_ids)); ids=torch.full((len(chunk),width),tokenizer.pad_token_id,dtype=torch.long); attention=torch.zeros((len(chunk),width),dtype=torch.long)
        for index,value in enumerate(full_ids): ids[index,:len(value)]=torch.tensor(value); attention[index,:len(value)]=1
        yield chunk,ids,attention,full_ids,prefixes
@torch.no_grad()
def score_endpoints(model_a:Any,model_b:Any,tokenizer:Any,records:list[dict[str,Any]],batch_size:int)->dict[str,Any]:
    sets=("A","B","holdout"); values={parent:{role:[] for role in sets} for parent in ("a","b")}; ids={role:[] for role in sets}; device=model_a.get_input_embeddings().weight.device
    for chunk,input_ids,attention,full_ids,prefixes in batches(records,tokenizer,batch_size):
        logits_a=model_a(input_ids.to(device),attention_mask=attention.to(device)).logits; logits_b=model_b(input_ids.to(device),attention_mask=attention.to(device)).logits
        for index,(row,full,prefix) in enumerate(zip(chunk,full_ids,prefixes)):
            targets=torch.tensor(full[prefix:],device=device); a=logits_a[index,prefix-1:prefix-1+len(targets)].float(); b=logits_b[index,prefix-1:prefix-1+len(targets)].float(); nll=lambda logits:float((torch.logsumexp(logits,-1)-logits.gather(1,targets[:,None]).squeeze(1)).mean()); values["a"][row["set"]].append(nll(a)); values["b"][row["set"]].append(nll(b)); ids[row["set"]].append(row["gid"])
    return {"record_ids":ids,"endpoint_nll_a":values["a"],"endpoint_nll_b":values["b"],"a_auc":auc_lower(values["a"]["A"],values["a"]["holdout"]),"b_auc":auc_lower(values["b"]["A"],values["b"]["holdout"])}

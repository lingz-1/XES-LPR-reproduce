"""qDKT resource adapter; old DIMKT sources remain unchanged."""
import sys
from pathlib import Path
import torch
from src.environment.kt_adapter import KTAdapter

class QDKTAdapter(KTAdapter):
    @torch.inference_mode()
    def counterfactual_gains(self,state,p,targets,candidates,chunk_size=256):
        if chunk_size<1 or not targets or any(not self.probes.get(k) for k in targets):
            raise ValueError("invalid request")
        if any(q not in self.eligible for q in candidates):raise ValueError("invalid candidate")
        before=self.diagnose(p)
        initial=sum(before[k] for k in targets)/len(targets)
        weights={}
        for k in targets:
            for q in self.probes[k]:
                i=self.mapping[q];weights[i]=weights.get(i,0.)+1/(len(targets)*len(self.probes[k]))
        ix=torch.tensor(list(weights),device=self.device,dtype=torch.long)
        w=torch.tensor(list(weights.values()),device=self.device,dtype=torch.float64)
        head=self.model.head
        weight=head.weight[ix];bias=head.bias[ix]
        result=[]
        for start in range(0,len(candidates),chunk_size):
            batch=candidates[start:start+chunk_size]
            ids=torch.tensor([self.mapping[q] for q in batch],device=self.device)
            responses=(p[0,ids]>=.5).long()
            ns=self.model.update(ids[:,None],responses[:,None],tuple(t.repeat(1,len(batch),1) for t in state))
            post=torch.nn.functional.linear(ns[0][-1],weight,bias).sigmoid()
            if not torch.isfinite(post).all():raise ValueError("invalid counterfactual")
            result.extend(((post.double()@w)-initial).cpu().tolist())
        return result

def load_adapter(kt_root,task_dir,device="cuda"):
    kt=Path(kt_root).resolve();task_dir=Path(task_dir)
    sys.path.insert(0,str(kt/"src"))
    from data_pipeline import read_json,digest
    from validate_kt import load_frozen
    from build_diagnostic import load_frozen_protocol
    from probe_selection import load_difficulty
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    lock=read_json(task_dir/"resource_lock.json")
    if lock["protocol"]!="xes-lpr-v2-qdkt-window" or lock["min_distinct_kcs"]!=20:raise ValueError("wrong task protocol")
    expected = lock["kt_source_sha256"]
    actual = {p.name:digest(p) for p in sorted((kt/"src").glob("*.py"))}
    missing = sorted(expected.keys()-actual.keys())
    modified = sorted(k for k in expected.keys() & actual.keys() if expected[k]!=actual[k])
    if missing or modified: raise ValueError(f"KT source differs from audit: missing={missing}, modified={modified}")
    added = sorted(actual.keys()-expected.keys())
    if added: print(f"[KT lock] {len(added)} additional source files allowed")
    data=kt/"artifacts/data";checkpoint=kt/"artifacts/checkpoints/qdkt/best.pt"
    if lock["checkpoint_sha256"]!="9faf2e572fd2839f221cc5d51e68aa535ea704795eb602951133dfec8649e692" or digest(checkpoint)!=lock["checkpoint_sha256"] or digest(data/"manifest.json")!=lock["data_manifest_sha256"]:
        raise ValueError("resource lock mismatch")
    model,ck,mapping,support,manifest=load_frozen(data,checkpoint,torch.device(device))
    if ck.get("architecture","qdkt")!="qdkt" or ck["epoch"]!=5:raise ValueError("unexpected checkpoint")
    probes,actions,dh=load_frozen_protocol(kt.parent,data)
    catalog=kt.parent/"processed/data/questions/question_kc.json"
    difficulty,dhash,dmhash=load_difficulty(catalog.parent/"difficulty/train",data,manifest,catalog,support)
    if (dh,dhash,dmhash)!=(lock["diagnostic_manifest_sha256"],lock["difficulty_sha256"],lock["difficulty_manifest_sha256"]):
        raise ValueError("diagnostic/difficulty lock mismatch")
    if len(probes)!=865 or sum(bool(qs) for qs in probes.values())!=861 or len(support["eligible_question_ids"])!=7545:
        raise ValueError("unexpected support")
    return QDKTAdapter(model,mapping,support,probes,actions,device,difficulty),lock

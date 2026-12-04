"""Frozen KT adapter; no policy training or future outcomes."""
import sys
from pathlib import Path
import torch

class KTAdapter:
    def __init__(self,model,mapping,support,probes,actions,device,difficulty=None):
        self.model=model.eval().requires_grad_(False)
        self.device=torch.device(device)
        self.mapping=dict(mapping)
        self.eligible=set(support["eligible_question_ids"])
        self.questions=tuple(sorted(self.eligible))
        self.probes={k:tuple(qs) for k,qs in probes.items()}
        self.actions={k:tuple(qs) for k,qs in actions.items()}
        self.kcs=tuple(sorted(self.probes))
        self.difficulty=difficulty or {}
        if set(self.probes)!=set(self.actions) or not self.eligible<=self.mapping.keys():
            raise ValueError("invalid resource vocabulary")
        if any(not set(qs)<=self.eligible for qs in (*self.probes.values(),*self.actions.values())):
            raise ValueError("unsupported pool item")
        self.unk=model.n_questions-1
        self._probe_indices={k:torch.tensor([self.mapping[q] for q in qs],device=self.device,dtype=torch.long) for k,qs in self.probes.items()}
        self._item_features=None
        # DIMKT's frozen output encoder is state-independent. Avoid encoding all
        # items at every step. The qDKT fallback uses its original predict_all.
        if hasattr(model,"features"):
            with torch.inference_mode():
                ids=torch.arange(model.n_questions,device=self.device)
                self._item_features=model.features(ids)[0]

    @torch.inference_mode()
    def initialize(self,questions,responses):
        if not questions or len(questions)!=len(responses) or any(r not in (0,1) for r in responses):
            raise ValueError("invalid initial history")
        q=torch.tensor([[self.mapping[x] if x in self.eligible else self.unk for x in questions]],device=self.device)
        r=torch.tensor([responses],device=self.device,dtype=torch.long)
        return self.model.update(q,r)

    @torch.inference_mode()
    def predict(self,state):
        p=(state[0][0]@self._item_features.T).sigmoid() if self._item_features is not None else self.model.predict_all(state)
        if not torch.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError("invalid KT probabilities")
        return p

    @torch.inference_mode()
    def diagnose(self,p):
        if p.shape!=(1,self.model.n_questions):raise ValueError("expected one learner")
        # Use the same Python arithmetic as the task audit, including threshold ties.
        values=p[0].cpu().tolist()
        return {k:sum(values[self.mapping[q]] for q in qs)/len(qs) if qs else None for k,qs in self.probes.items()}

    @torch.inference_mode()
    def advance(self,state,question,response):
        if question not in self.eligible or response not in (0,1):raise ValueError("invalid interaction")
        q=torch.tensor([[self.mapping[question]]],device=self.device)
        r=torch.tensor([[response]],device=self.device)
        return self.model.update(q,r,state)

    @torch.inference_mode()
    def counterfactual_gains(self,state,p,targets,candidates,chunk_size=256):
        """Isolated diagnostic oracle, deterministic threshold only; no mutation.
        Use original predictor for each batch (cached DIMKT item vectors).
        """
        if chunk_size<1 or not targets or any(not self.probes.get(k) for k in targets):
            raise ValueError("invalid counterfactual request")
        if any(q not in self.eligible for q in candidates):raise ValueError("invalid candidate")
        before=self.diagnose(p)
        initial=sum(before[k] for k in targets)/len(targets)
        # Weight shared question links once per target, exactly as equal KC means.
        weights={}
        for k in targets:
            for q in self.probes[k]:
                i=self.mapping[q];weights[i]=weights.get(i,0.)+1/(len(targets)*len(self.probes[k]))
        ix=torch.tensor(list(weights),device=self.device,dtype=torch.long)
        w=torch.tensor(list(weights.values()),device=self.device,dtype=torch.float64)
        result=[]
        for start in range(0,len(candidates),chunk_size):
            batch=candidates[start:start+chunk_size]
            ids=torch.tensor([self.mapping[q] for q in batch],device=self.device)
            responses=(p[0,ids]>=.5).long()
            repeated=tuple(t.repeat(1,len(batch),1) for t in state)
            next_state=self.model.update(ids[:,None],responses[:,None],repeated)
            if self._item_features is not None:
                post=(next_state[0][0]@self._item_features[ix].T).sigmoid()
            else:post=self.predict(next_state)[:,ix]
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
    if lock["protocol"]!="xes-lpr-v1-window" or lock["min_distinct_kcs"]!=20:raise ValueError("wrong task protocol")
    if lock["kt_source_sha256"]!={p.name:digest(p) for p in sorted((kt/"src").glob("*.py"))}:raise ValueError("KT source differs from audit")
    data=kt/"artifacts/data";checkpoint=kt/"artifacts/checkpoints/dimkt/best.pt"
    if digest(checkpoint)!=lock["checkpoint_sha256"] or digest(data/"manifest.json")!=lock["data_manifest_sha256"]:
        raise ValueError("resource lock mismatch")
    model,ck,mapping,support,manifest=load_frozen(data,checkpoint,torch.device(device))
    if ck.get("architecture")!="dimkt" or ck["epoch"]!=14:raise ValueError("unexpected checkpoint")
    probes,actions,dh=load_frozen_protocol(kt.parent,data)
    catalog=kt.parent/"processed/data/questions/question_kc.json"
    difficulty,dhash,dmhash=load_difficulty(catalog.parent/"difficulty/train",data,manifest,catalog,support)
    if (dh,dhash,dmhash)!=(lock["diagnostic_manifest_sha256"],lock["difficulty_sha256"],lock["difficulty_manifest_sha256"]):
        raise ValueError("diagnostic/difficulty lock mismatch")
    if len(probes)!=865 or sum(bool(qs) for qs in probes.values())!=861 or len(support["eligible_question_ids"])!=7545:
        raise ValueError("unexpected support")
    return KTAdapter(model,mapping,support,probes,actions,device,difficulty),lock

"""Evaluate frozen qDKT on held-out tails of *observed* task histories.

Teacher forcing uses true previous responses. Free rollout uses sampled previous
responses while following the same observed question sequence. This is an
observational sequence diagnostic, NOT counterfactual learning-gain validation.
"""
import argparse
import json
from pathlib import Path
import torch
from experiments.reliable_lpr.load_resources import load

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("kt-root","task-dir","protocol","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--students",type=int,default=128)
    p.add_argument("--horizon",type=int,default=10)
    p.add_argument("--prefix-frac",type=float,default=.5)
    p.add_argument("--rollouts",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.output.exists():p.error("output already exists")
    if min(a.students,a.horizon,a.rollouts)<1 or not 0<a.prefix_frac<1:p.error("invalid parameters")
    sim,tasks,mapping,eligible,sha=load(a.kt_root,a.task_dir,a.protocol,a.device)
    gen=torch.Generator().manual_seed(a.seed)
    rng=torch.Generator(device=sim.device).manual_seed(a.seed+1)
    candidates=[]
    for task in tasks["valid"]:
        n=len(task.questions)
        cut=max(1,int(n*a.prefix_frac))
        if cut>=n:continue
        tail=[(mapping[q],int(y)) for q,y in zip(task.questions[cut:],task.responses[cut:]) if q in eligible]
        if len(tail)<a.horizon:continue
        prefix=[(mapping[q] if q in eligible else sim.model.n_questions-1,int(y)) for q,y in zip(task.questions[:cut],task.responses[:cut])]
        if not prefix:continue
        candidates.append((task.task_id,prefix,tail[:a.horizon]))
    if not candidates:raise ValueError("No validation task has sufficient observed tail; try smaller --horizon")
    selected=[candidates[i] for i in torch.randperm(len(candidates),generator=gen)[:a.students].tolist()]
    metrics={str(t):{"n":0,"tf_brier":0.,"free_brier":0.,"tf_logloss":0.,"free_logloss":0.,
                     "tf_accuracy":0.,"free_accuracy":0.,"mean_abs_probability_gap":0.} for t in range(1,a.horizon+1)}
    for _,prefix,tail in selected:
        q=torch.tensor([[x for x,_ in prefix]],device=sim.device)
        y=torch.tensor([[x for _,x in prefix]],device=sim.device)
        initial=sim.model.update(q,y)
        tf=tuple(x.clone() for x in initial)
        free=[tuple(x.clone() for x in initial) for _ in range(a.rollouts)]
        for t,(qi,yi) in enumerate(tail,1):
            question=torch.tensor([qi],device=sim.device)
            true=torch.tensor([yi],device=sim.device)
            pt=sim.model.score(tf[0][-1],question).sigmoid()
            pf=torch.stack([sim.model.score(st[0][-1],question).sigmoid() for st in free]).mean(0)
            eps=1e-6
            row=metrics[str(t)]
            row["n"]+=1
            for label,pred in (("tf",pt),("free",pf)):
                row[label+"_brier"]+=float(((pred-true.float())**2).mean())
                row[label+"_logloss"]+=float(-(true.float()*pred.clamp(eps,1-eps).log()+(1-true.float())*(1-pred).clamp(eps,1-eps).log()).mean())
                row[label+"_accuracy"]+=float(((pred>=.5)==true.bool()).float().mean())
            row["mean_abs_probability_gap"]+=float((pt-pf).abs().mean())
            tf=sim.model.update(question[:,None],true[:,None],tf)
            next_free=[]
            for st in free:
                prob=sim.model.score(st[0][-1],question).sigmoid()
                sampled=(torch.rand(prob.shape,device=sim.device,generator=rng)<prob).long()
                next_free.append(sim.model.update(question[:,None],sampled[:,None],st))
            free=next_free
    for row in metrics.values():
        n=row["n"]
        for k in row:
            if k!="n":row[k]/=n
    report={"schema":"qdkt-observed-tail-multistep-v1","note":"Free rollout follows actual future questions but samples its own responses; not an evaluation of counterfactual recommended paths.","protocol_sha256":sha,
            "seed":a.seed,"eligible_validation_tasks":len(candidates),"students":len(selected),
            "horizon":a.horizon,"prefix_frac":a.prefix_frac,"rollouts":a.rollouts,
            "per_step":metrics}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

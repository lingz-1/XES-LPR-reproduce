"""One-step diagnostic of frozen qDKT feedback, without PPO training."""
import argparse
import json
from pathlib import Path
import torch
from experiments.reliable_lpr.load_resources import load
from experiments.reliable_lpr.reference_policy import ReferencePolicy
from experiments.reliable_lpr.graph import load_graph
from experiments.reliable_lpr.rollout import stack_tasks, target_value

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("kt-root","task-dir","protocol","graph","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--students",type=int,default=64)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.students<1:p.error("--students must be positive")
    if a.output.exists():p.error("output already exists")
    sim,tasks,mapping,eligible,sha=load(a.kt_root,a.task_dir,a.protocol,a.device)
    protocol=json.loads(a.protocol.read_text(encoding="utf-8-sig"))
    edges,_=load_graph(a.graph,protocol["practice_by_kc"])
    ref=ReferencePolicy(sim,protocol,edges,"direct")
    rows,_=sim.prepare(tasks["valid"],mapping,eligible)
    if not rows:raise ValueError("no eligible validation tasks")
    # Deterministic sample, shared actions and initial states across interventions.
    gen=torch.Generator().manual_seed(a.seed)
    selected=[rows[i] for i in torch.randperm(len(rows),generator=gen)[:a.students].tolist()]
    ids,state,_,goal=stack_tasks(selected)
    initial=sim.diagnose(state)
    tried=torch.zeros((len(ids),len(sim.questions)),device=sim.device,dtype=torch.bool)
    uniforms=torch.full((len(ids),),.5,device=sim.device)
    action=ref.choose(initial,goal,ref.prepare(goal),tried,0,1,uniforms)
    q=sim.actions[action]
    probability=sim.model.score(state[0][-1],q).sigmoid()
    random=torch.Generator(device=sim.device).manual_seed(a.seed+1)
    sampled=(torch.rand(probability.shape,device=sim.device,generator=random)<probability).long()
    start_value=target_value(initial,goal)
    start_mastered=((initial>=.5)&goal).sum(1)
    denominator=(goal.sum(1)-start_mastered).clamp_min(1)
    result={"schema":"qdkt-one-step-feedback-v1","seed":a.seed,"protocol_sha256":sha,
            "selected_tasks":len(ids),"feedback_probability_mean":float(probability.mean()),
            "zero_step":{"gain":0.0,"ep":0.0,"lost":0,"gained":0},"conditions":{}}
    for label,y in (("correct",torch.ones_like(sampled)),("incorrect",torch.zeros_like(sampled)),("sampled",sampled)):
        new=sim.model.update(q[:,None],y[:,None],state)
        after=sim.diagnose(new)
        gain=target_value(after,goal)-start_value
        end_mastered=((after>=.5)&goal).sum(1)
        ep=(end_mastered-start_mastered).float()/denominator
        gained=((initial<.5)&(after>=.5)&goal).sum(1)
        lost=((initial>=.5)&(after<.5)&goal).sum(1)
        result["conditions"][label]={
            "mean_gain":float(gain.mean()),"mean_ep":float(ep.mean()),
            "positive_gain_fraction":float((gain>0).float().mean()),
            "negative_gain_fraction":float((gain<0).float().mean()),
            "mean_newly_mastered":float(gained.float().mean()),
            "mean_lost_mastery":float(lost.float().mean()),
            "total_newly_mastered":int(gained.sum()),"total_lost_mastery":int(lost.sum()),
            "feedback_correct_fraction":float(y.float().mean())}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    main()

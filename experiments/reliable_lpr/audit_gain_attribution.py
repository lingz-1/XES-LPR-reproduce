"""Audit goal-KC simulated gain attribution for a fixed qDKT, no training.

Compare seeded untrained and trained PPO under paired random tapes. The KC
prerequisite graph is candidate/unverified: categories are structural proxies,
not causal evidence of learning.
"""
import argparse
import json
from pathlib import Path
import torch
from experiments.reliable_lpr.load_resources import load
from experiments.reliable_lpr.graph import load_graph
from experiments.reliable_lpr.graph_features import prerequisite_matrix
from experiments.reliable_lpr.reference_policy import ReferencePolicy
from experiments.reliable_lpr.rollout import stack_tasks, target_value
from experiments.reliable_lpr.ppo import Policy

@torch.no_grad()
def evaluate(sim,policy,rows,links,pre_matrix,feedback,action_uniforms):
    ids,state,_,goal=stack_tasks(rows)
    state=tuple(x.clone() for x in state)
    diag=sim.diagnose(state)
    start=diag.clone()
    tried=torch.zeros((len(ids),len(sim.questions)),dtype=torch.bool,device=sim.device)
    stats={"steps":0,"feedback_correct":0,"positive_gain":0.,"negative_gain":0.,
           "signed":{"direct":0.,"prerequisite":0.,"unrelated":0.},
           "positive":{"direct":0.,"prerequisite":0.,"unrelated":0.},
           "negative":{"direct":0.,"prerequisite":0.,"unrelated":0.},
           "positive_steps":0,"positive_unrelated_steps":0}
    for t in range(feedback.shape[0]):
        action=policy.choose(diag,goal,tried,t,feedback.shape[0],action_uniforms[t])
        # A multi-KC question can directly link to several KCs.
        direct=links[:,action].T.bool() & goal
        pre=((direct.float()@pre_matrix.T.float())>0)&goal&~direct
        unrelated=goal&~direct&~pre
        old=diag
        state,diag,y=sim.step(state,action,feedback[t])
        tried.scatter_(1,action[:,None],True)
        delta=diag-old
        stats["steps"]+=len(ids)
        stats["feedback_correct"]+=int(y.sum())
        positive_total=(delta.clamp_min(0)*goal).sum(1)
        unrelated_positive=(delta.clamp_min(0)*unrelated).sum(1)
        stats["positive_steps"]+=int((positive_total>0).sum())
        stats["positive_unrelated_steps"]+=int(((positive_total>0)&(unrelated_positive>0)).sum())
        for name,mask in (("direct",direct),("prerequisite",pre),("unrelated",unrelated)):
            stats["signed"][name]+=float((delta*mask).sum())
            stats["positive"][name]+=float((delta.clamp_min(0)*mask).sum())
            stats["negative"][name]+=float(((-delta).clamp_min(0)*mask).sum())
    gain=target_value(diag,goal)-target_value(start,goal)
    e0=((start>=.5)&goal).sum(1)
    e1=((diag>=.5)&goal).sum(1)
    ep=(e1-e0).float()/(goal.sum(1)-e0).clamp_min(1)
    stats["mean_gain"]=float(gain.mean())
    stats["mean_ep"]=float(ep.mean())
    stats["feedback_accuracy"]=stats.pop("feedback_correct")/stats["steps"]
    stats["positive_unrelated_share"]=stats["positive"]["unrelated"]/max(sum(stats["positive"].values()),1e-12)
    stats["positive_unrelated_step_fraction"]=stats["positive_unrelated_steps"]/max(stats["positive_steps"],1)
    return stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("kt-root","task-dir","protocol","graph","checkpoint","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--students",type=int,default=16)
    p.add_argument("--horizon",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.students<1 or a.horizon<1:p.error("positive students and horizon required")
    if a.output.exists():p.error("output already exists")
    sim,tasks,mapping,eligible,sha=load(a.kt_root,a.task_dir,a.protocol,a.device)
    protocol=json.loads(a.protocol.read_text(encoding="utf-8-sig"))
    edges,graph_info=load_graph(a.graph,protocol["practice_by_kc"])
    reference=ReferencePolicy(sim,protocol,edges,"direct")
    links=reference.links
    pre_matrix=prerequisite_matrix(sim.kcs,edges,sim.device)
    rows,_=sim.prepare(tasks["valid"],mapping,eligible)
    if not rows:raise ValueError("no valid tasks")
    generator=torch.Generator().manual_seed(a.seed)
    rows=[rows[i] for i in torch.randperm(len(rows),generator=generator)[:a.students].tolist()]
    checkpoint=torch.load(a.checkpoint,map_location=sim.device,weights_only=False)
    cfg=checkpoint["config"]
    graph_enabled=cfg["mode"] in ("M1","M4")
    matrix=pre_matrix if graph_enabled else None
    def make_policy():
        return Policy(links,matrix,candidate_matrix=pre_matrix).to(sim.device).eval()
    torch.manual_seed(cfg["seed"])
    before=make_policy()
    after=make_policy()
    after.load_state_dict(checkpoint["policy"],strict=True)
    rng=torch.Generator(device=sim.device).manual_seed(a.seed+100)
    feedback=torch.rand((a.horizon,len(rows)),device=sim.device,generator=rng)
    actions=torch.rand((a.horizon,len(rows)),device=sim.device,generator=rng)
    report={"schema":"single-kt-gain-attribution-v1","note":"Candidate/unverified KC edges; structural attribution is not causal attribution.",
            "protocol_sha256":sha,"checkpoint":str(a.checkpoint),"checkpoint_mode":cfg["mode"],
            "checkpoint_updates":cfg["updates"],"students":len(rows),"horizon":a.horizon,
            "graph":graph_info,"untrained":evaluate(sim,before,rows,links,pre_matrix,feedback,actions),
            "trained":evaluate(sim,after,rows,links,pre_matrix,feedback,actions)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    main()

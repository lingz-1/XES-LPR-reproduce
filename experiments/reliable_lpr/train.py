"""Train nominal KC PPO and evaluate fixed educational references."""
import argparse
import json
from pathlib import Path
import torch
from experiments.reliable_lpr.load_resources import load
from experiments.reliable_lpr.graph import load_graph
from experiments.reliable_lpr.reference_policy import ReferencePolicy
from experiments.reliable_lpr.rollout import stack_tasks,rollout,reference_callback
from experiments.reliable_lpr.ppo import Policy,collect,update
from experiments.reliable_lpr.graph_features import prerequisite_matrix
from experiments.reliable_lpr.transition_adapter import TransitionAdapter
from experiments.reliable_lpr.historical_constraint import HistoricalConstraint
from experiments.reliable_lpr.calibration import build_calibration
from experiments.reliable_lpr.robust_ppo import robust_update

def tapes(h,b,device,generator):
    return tuple(torch.rand((h,b),device=device,generator=generator) for _ in range(2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("kt-root","task-dir","protocol","graph","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=20)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--updates",type=int,default=64)
    p.add_argument("--eval-repeats",type=int,default=8)
    p.add_argument("--mode",choices=["M0","M1","M2","M3","M4"],default="M0")
    p.add_argument("--reward",choices=["gain","ep"],default="gain",help="PPO reward: continuous goal gain or per-step Ep increment")
    p.add_argument("--rank",type=int,default=4)
    p.add_argument("--radius",type=float,default=.05)
    p.add_argument("--trials",type=int,default=12)
    p.add_argument("--search-repeats",type=int,default=4)
    p.add_argument("--calibration-students",type=int,default=128)
    p.add_argument("--delta",type=float,default=.002)
    p.add_argument("--group-delta",type=float,default=.005)
    a=p.parse_args()
    if min(a.horizon,a.batch,a.updates,a.eval_repeats)<1:p.error("positive counts required")
    if a.reward=="ep" and a.mode in ("M2","M3","M4"):
        p.error("Ep reward comparison currently supports nominal M0/M1 only")
    if a.output.exists():p.error("output already exists")
    torch.manual_seed(a.seed)
    sim,tasks,mapping,eligible,sha=load(a.kt_root,a.task_dir,a.protocol,a.device)
    protocol=json.loads(a.protocol.read_text(encoding="utf-8-sig"))
    edges,graph_info=load_graph(a.graph,protocol["practice_by_kc"])
    refs={m:ReferencePolicy(sim,protocol,edges,m) for m in ("direct","prerequisite","mixed")}
    candidate_matrix=prerequisite_matrix(sim.kcs,edges,sim.device)
    matrix=candidate_matrix if a.mode in ("M1","M4") else None
    policy=Policy(refs["direct"].links,matrix,candidate_matrix=candidate_matrix).to(sim.device)
    robust=a.mode in ("M2","M3","M4")
    calibration_info=None
    if robust:
        support=json.loads((a.kt_root/"artifacts/data/model_support.json").read_text(encoding="utf-8"))
        batches,calibration_info=build_calibration(a.kt_root/"artifacts/data",mapping,support,sim.device,students=a.calibration_students,seed=a.seed)
        constraint=HistoricalConstraint(sim.model,batches,delta=a.delta,group_delta=a.group_delta)
        adapter=TransitionAdapter(sim.model,a.rank,a.radius)
    def reference_factory(candidate):
        return ReferencePolicy(candidate,protocol,edges,"mixed")
    optimizer=torch.optim.Adam(policy.parameters(),lr=.001)
    rows={};coverage={}
    for split,ts in tasks.items():
        rows[split],excluded=sim.prepare(ts,mapping,eligible)
        coverage[split]={"total":len(ts),"retained":len(rows[split]),"excluded":excluded}
        if not rows[split]:raise ValueError("no eligible tasks: "+split)
    a.output.mkdir(parents=True,exist_ok=False)
    config={**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        "protocol_sha256":sha,"graph":graph_info,"coverage":coverage,
        "calibration":calibration_info,"reference":"mixed","lr":.001,"gamma":1.,"lambda":.95,"clip":.2,"epochs":3}
    (a.output/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    rng=torch.Generator(device=sim.device).manual_seed(a.seed)
    sampler=torch.Generator().manual_seed(a.seed)
    search_rng=torch.Generator(device=sim.device).manual_seed(a.seed+200000)
    with (a.output/"train.jsonl").open("x",encoding="utf-8") as f:
        for i in range(a.updates):
            ix=torch.randint(len(rows["train"]),(a.batch,),generator=sampler).tolist()
            _,state,_,goal=stack_tasks([rows["train"][j] for j in ix])
            if robust:
                result={"update":i+1,**robust_update(adapter,constraint,protocol,mapping,tasks["train"],eligible,[rows["train"][j] for j in ix],policy,optimizer,reference_factory,rng,horizon=a.horizon,search_repeats=a.search_repeats,trials=a.trials,objective="absolute" if a.mode=="M2" else "relative",search_generator=search_rng)}
            else:
                rec=collect(sim,policy,state,goal,*tapes(a.horizon,a.batch,sim.device,rng),reward_mode=a.reward)
                result={"update":i+1,**update(policy,optimizer,rec)}
            f.write(json.dumps(result)+"\n");f.flush()
            print(result,flush=True)
    torch.save({"policy":policy.state_dict(),"config":config},a.output/"policy.pt")
    policy.eval()
    rng=torch.Generator(device=sim.device).manual_seed(a.seed+100000)
    with (a.output/"validation.jsonl").open("x",encoding="utf-8") as f:
        for start in range(0,len(rows["valid"]),a.batch):
            batch=rows["valid"][start:start+a.batch]
            ids,state,_,goal=stack_tasks(batch)
            callbacks={"ppo":policy.choose,**{m:reference_callback(r,goal) for m,r in refs.items()}}
            for rep in range(a.eval_repeats):
                feedback,actions=tapes(a.horizon,len(ids),sim.device,rng)
                results={m:rollout(sim,state,goal,cb,feedback,actions) for m,cb in callbacks.items()}
                for j,tid in enumerate(ids):
                    scores={m:{k:float(r[k][j]) for k in ("gain","ep","repeat_rate")} for m,r in results.items()}
                    f.write(json.dumps({"task_id":tid,"student_id":batch[j][1],"repeat":rep,
                        "scores":scores,"relative_gain":{m:scores["ppo"]["gain"]-scores[m]["gain"] for m in refs}},allow_nan=False)+"\n")
            f.flush()
            print("validation",start+len(ids),"/",len(rows["valid"]),flush=True)

if __name__=="__main__":main()

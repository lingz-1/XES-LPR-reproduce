"""Finite derivative-free search; not a certificate of worst-case value."""
import torch
from experiments.reliable_lpr.simulator import Simulator
from experiments.reliable_lpr.rollout import paired_gain,reference_callback,stack_tasks

@torch.no_grad()
def search(adapter,constraint,protocol,mapping,tasks,eligible,nominal_rows,
           policy,reference_factory,feedback,actions,generator,trials=12,objective="relative"):
    if objective not in ("relative","absolute"):raise ValueError("unknown objective")
    if trials<1 or not nominal_rows:raise ValueError("invalid search budget")
    ids,state,_,goal=stack_tasks(nominal_rows)
    if feedback.ndim!=3 or feedback.shape!=actions.shape or feedback.shape[2]!=len(ids):
        raise ValueError("expected repeat x horizon x task tapes")
    by_id={t.task_id:t for t in tasks}
    if len(by_id)!=len(tasks):raise ValueError("duplicate task IDs")
    selected=[by_id[i] for i in ids]
    device=adapter.weight.device
    best=None;best_value=float("inf");records=[]
    zero=torch.zeros_like(adapter.weight)
    for i in range(trials+1):
        if i==0:delta=zero
        elif i%2==0 and best is not None:
            delta=adapter.project(best+adapter.sample(generator,.25))
        else:
            delta=adapter.sample(generator,.25+.75*(i%4)/3)
        model=adapter.build(delta)
        check=constraint.check(model)
        row={"trial":i,"norm":float(delta.norm()),"constraint":check}
        if check["accepted"]:
            sim=Simulator(model,mapping,protocol,device)
            # Replay identical observed prefixes under each candidate dynamics.
            # Keep nominal task membership and targets, even if mastery changes.
            states=[]
            for task in selected:
                q=torch.tensor([[mapping[x] if x in eligible else model.n_questions-1 for x in task.questions]],device=device)
                r=torch.tensor([task.responses],device=device)
                states.append(model.update(q,r))
            initial=tuple(torch.cat([s[j] for s in states],dim=1) for j in range(len(states[0])))
            ref=reference_callback(reference_factory(sim),goal)
            gains=[]
            for f,a in zip(feedback,actions):
                result=paired_gain(sim,initial,goal,policy.choose,ref,f,a)
                gains.append(result["relative_gain"] if objective=="relative" else result["policy"]["gain"])
            value=float(torch.stack(gains).mean())
            if not torch.isfinite(torch.tensor(value)):raise ValueError("nonfinite path value")
            row["objective_value"]=value
            if value<best_value:
                best_value=value
                best=delta.clone()
        records.append(row)
        del model
    if best is None:raise RuntimeError("no feasible dynamics including nominal")
    return best,{"worst_observed_value":best_value,"objective":objective,"trials":records,
        "accepted":sum(r["constraint"]["accepted"] for r in records),
        "limitation":"Finite search on fixed development tapes; not a certified infimum."}

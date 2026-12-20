"""Alternating relative robust PPO update.
Reference affects adversarial model selection, not the fixed-model policy gradient.
"""
import torch
from experiments.reliable_lpr.adversarial_search import search
from experiments.reliable_lpr.simulator import Simulator
from experiments.reliable_lpr.ppo import collect,update
from experiments.reliable_lpr.rollout import stack_tasks

def robust_update(adapter,constraint,protocol,mapping,tasks,eligible,rows,
                  policy,optimizer,reference_factory,generator,horizon=20,
                  search_repeats=4,trials=12,objective="relative",search_generator=None):
    if search_generator is None:raise ValueError("separate search generator required")
    if objective not in ("relative","absolute"):raise ValueError("unknown objective")
    if min(horizon,search_repeats,trials)<1:raise ValueError("invalid search configuration")
    ids,_,_,goal=stack_tasks(rows)
    device=adapter.weight.device
    shape=(search_repeats,horizon,len(ids))
    feedback=torch.rand(shape,device=device,generator=search_generator)
    actions=torch.rand(shape,device=device,generator=search_generator)
    delta,report=search(adapter,constraint,protocol,mapping,tasks,eligible,rows,
                        policy,reference_factory,feedback,actions,search_generator,trials,objective)
    model=adapter.build(delta)
    sim=Simulator(model,mapping,protocol,device)
    by_id={t.task_id:t for t in tasks}
    # Preserve batch order and duplicate sampled tasks.
    states=[]
    with torch.no_grad():
        for tid in ids:
            task=by_id[tid]
            q=torch.tensor([[mapping[x] if x in eligible else model.n_questions-1 for x in task.questions]],device=device)
            r=torch.tensor([task.responses],device=device)
            states.append(model.update(q,r))
        state=tuple(torch.cat([s[j] for s in states],dim=1) for j in range(len(states[0])))
    # Fresh independent tapes after model selection.
    shape=(horizon,len(ids))
    f=torch.rand(shape,device=device,generator=generator)
    a=torch.rand(shape,device=device,generator=generator)
    records=collect(sim,policy,state,goal,f,a)
    metrics=update(policy,optimizer,records)
    return {"training":metrics,"search":report,"selected_delta_norm":float(delta.norm()),
        "objective":objective+"_robust","search_repeats":search_repeats,
        "note":"Reference value is constant for fixed selected dynamics; PPO optimizes absolute gain in that model."}

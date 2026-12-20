"""Common rollout for reference and learned policies.
Policy callback receives (diag, goal, tried, step, horizon, action_uniform).
Feedback uniforms are separate from action uniforms.
"""
import torch

def stack_tasks(rows):
    if not rows:raise ValueError("empty task batch")
    ids=[r[0] for r in rows]
    state=tuple(torch.cat([r[2][i] for r in rows],dim=1) for i in range(len(rows[0][2])))
    return ids,state,torch.stack([r[3] for r in rows]),torch.stack([r[4] for r in rows])

def target_value(diag,goal):
    if diag.shape!=goal.shape or not goal.any(1).all():
        raise ValueError("invalid goal")
    return (diag*goal).sum(1)/goal.sum(1)

@torch.no_grad()
def rollout(sim,state,goal,choose,feedback_uniforms,action_uniforms):
    if feedback_uniforms.ndim!=2 or feedback_uniforms.shape!=action_uniforms.shape:
        raise ValueError("invalid random tapes")
    horizon,batch=feedback_uniforms.shape
    if horizon<1 or batch!=goal.shape[0]:
        raise ValueError("invalid rollout shape")
    state=tuple(x.clone() for x in state)
    diag=sim.diagnose(state)
    initial=diag.clone()
    tried=torch.zeros((batch,len(sim.questions)),device=diag.device,dtype=torch.bool)
    values=[target_value(diag,goal)]
    actions=[];responses=[];rewards=[]
    for t in range(horizon):
        action=choose(diag,goal,tried,t,horizon,action_uniforms[t])
        state,diag,y=sim.step(state,action,feedback_uniforms[t])
        tried.scatter_(1,action[:,None],True)
        v=target_value(diag,goal)
        rewards.append(v-values[-1])
        values.append(v)
        actions.append(action);responses.append(y)
    e0=((initial>=.5)&goal).sum(1)
    e1=((diag>=.5)&goal).sum(1)
    denom=goal.sum(1)-e0
    ep=torch.where(denom>0,(e1-e0).float()/denom.clamp_min(1),torch.full_like(denom,float("nan"),dtype=torch.float))
    return {"actions":torch.stack(actions),"responses":torch.stack(responses),
        "rewards":torch.stack(rewards),"values":torch.stack(values),
        "gain":values[-1]-values[0],"ep":ep,
        "repeat_rate":1-tried.sum(1).float()/horizon,
        "initial":initial,"final":diag}

def reference_callback(policy,goal):
    pre=policy.prepare(goal)
    return lambda diag,g,tried,t,h,u:policy.choose(diag,g,pre,tried,t,h,u)

def paired_gain(sim,state,goal,policy,reference,feedback_uniforms,action_uniforms):
    a=rollout(sim,state,goal,policy,feedback_uniforms,action_uniforms)
    b=rollout(sim,state,goal,reference,feedback_uniforms,action_uniforms)
    return {"policy":a,"reference":b,"relative_gain":a["gain"]-b["gain"]}

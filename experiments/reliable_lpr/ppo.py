"""KC-only PPO under Bernoulli feedback; no counterfactual gain features."""
import torch
from torch import nn
from torch.distributions import Categorical
from experiments.reliable_lpr.rollout import target_value

class Policy(nn.Module):
    def __init__(self, links, prerequisite_matrix=None, candidate_matrix=None):
        super().__init__()
        self.register_buffer("links",links.float())
        self.graph_enabled=prerequisite_matrix is not None
        if candidate_matrix is not None:
            if candidate_matrix.shape!=(links.shape[0],links.shape[0]):raise ValueError('invalid candidate matrix')
            self.register_buffer('candidate_matrix',candidate_matrix.float())
        else:
            self.candidate_matrix=None
        if prerequisite_matrix is not None:
            if prerequisite_matrix.shape!=(links.shape[0],links.shape[0]):raise ValueError("invalid prerequisite matrix")
            self.register_buffer("prerequisite_matrix",prerequisite_matrix.float())
        self.actor=nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,7))
        self.critic=nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.orthogonal_(self.actor[-1].weight,gain=.02)
        nn.init.zeros_(self.actor[-1].bias)
    def forward(self,diag,goal,tried,t,horizon):
        g=goal.float()
        n=g.sum(1).clamp_min(1)
        weak=g*(diag<.5)
        obs=torch.stack([target_value(diag,goal),weak.sum(1)/n,diag.mean(1),
            diag.std(1,unbiased=False),torch.ones_like(n)*torch.as_tensor(t,device=n.device)/horizon,n.log()/4],1)
        count=self.links.sum(0).clamp_min(1)
        hit=(g@self.links)/count
        deficit=((1-diag)*g)@self.links/count
        general=(1-diag)@self.links/count
        features=torch.stack([hit,deficit,general,(weak@self.links)/count,tried.float()],1)
        if self.graph_enabled:
            pre=(g@self.prerequisite_matrix>0).float()*(1-g)
            pre_hit=(pre@self.links)/count
            pre_gap=((1-diag)*pre)@self.links/count
            features=torch.cat([features,pre_hit[:,None],pre_gap[:,None]],dim=1)
        else:
            features=torch.cat([features,torch.zeros_like(features[:,:2])],dim=1)
        logits=torch.bmm(self.actor(obs)[:,None],features).squeeze(1)
        candidate=g if self.candidate_matrix is None else torch.maximum(g,(g@self.candidate_matrix>0).float())
        allowed=(candidate@self.links)>0
        if not allowed.any(1).all():raise ValueError('no target/prerequisite-linked actions')
        fresh=allowed & ~tried
        allowed=torch.where(fresh.any(1,keepdim=True),fresh,allowed)
        logits=logits.masked_fill(~allowed,-torch.inf)
        return Categorical(logits=logits),self.critic(obs).squeeze(1)
    @torch.no_grad()
    def choose(self,diag,goal,tried,t,h,u):
        dist,_=self(diag,goal,tried,t,h)
        return (dist.probs.cumsum(1)<=u[:,None]).sum(1).clamp_max(dist.probs.shape[1]-1)

def ep_value(diag,goal,initial_unmastered):
    """Ep numerator at a state, normalized by the fixed initial unmastered count."""
    return ((diag >= .5) & goal).sum(1).float() / initial_unmastered.clamp_min(1)


@torch.no_grad()
def collect(sim,policy,state,goal,feedback,action_uniform,reward_mode="gain"):
    if reward_mode not in ("gain","ep"):
        raise ValueError("reward_mode must be gain or ep")
    h,b=feedback.shape
    if feedback.shape!=action_uniform.shape or h<1:raise ValueError("invalid tapes")
    state=tuple(x.clone() for x in state)
    diag=sim.diagnose(state)
    tried=torch.zeros((b,len(sim.questions)),device=diag.device,dtype=torch.bool)
    initial_unmastered=((diag < .5) & goal).sum(1)
    if reward_mode == "ep" and not (initial_unmastered > 0).all():
        raise ValueError("Ep requires at least one initially unmastered goal KC")
    records=[]
    for t in range(h):
        dist,v=policy(diag,goal,tried,t,h)
        a=(dist.probs.cumsum(1)<=action_uniform[t,:,None]).sum(1).clamp_max(dist.probs.shape[1]-1)
        new,nd,y=sim.step(state,a,feedback[t])
        if reward_mode == "ep":
            reward=ep_value(nd,goal,initial_unmastered)-ep_value(diag,goal,initial_unmastered)
        else:
            reward=target_value(nd,goal)-target_value(diag,goal)
        records.append((diag,goal,tried.clone(),a,dist.log_prob(a),v,reward))
        tried.scatter_(1,a[:,None],True)
        state,diag=new,nd
    return records

def update(policy,optimizer,records,epochs=3,minibatch=128,lam=.95,clip=.2,entropy=.005):
    h=len(records)
    diag,goal,tried,act,oldlog,value,reward=map(torch.stack,zip(*records))
    b=act.shape[1]
    adv=torch.zeros_like(reward)
    carry=torch.zeros_like(reward[0])
    future=torch.zeros_like(carry)
    for t in reversed(range(h)):
        carry=reward[t]+future-value[t]+lam*carry
        adv[t]=carry
        future=value[t]
    returns=adv+value
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
    # Mix time steps and tasks in each minibatch.
    losses=[]
    for _ in range(epochs):
        for flat in torch.randperm(h*b,device=act.device).split(minibatch):
            t=flat//b
            ix=flat%b
            dist,v=policy(diag[t,ix],goal[t,ix],tried[t,ix],t,h)
            ratio=(dist.log_prob(act[t,ix])-oldlog[t,ix]).exp()
            a=adv[t,ix]
            actor=-torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a).mean()
            loss=actor+.5*(v-returns[t,ix]).square().mean()-entropy*dist.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(),.5)
            optimizer.step()
            losses.append(float(loss.detach()))
    return {"loss":sum(losses)/len(losses),"mean_gain":float(reward.sum(0).mean())}

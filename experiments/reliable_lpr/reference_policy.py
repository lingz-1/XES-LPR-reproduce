"""Fixed educational reference policies; no simulated gain lookahead."""
import torch

def prerequisite_closure(targets, edges, depth=2):
    if depth < 0:
        raise ValueError("negative depth")
    parents={}
    for source,target in edges:
        parents.setdefault(target,set()).add(source)
    seen=set(targets)
    frontier=set(targets)
    for _ in range(depth):
        frontier={p for k in frontier for p in parents.get(k,())}-seen
        seen.update(frontier)
    return seen-set(targets)

class ReferencePolicy:
    def __init__(self, sim, protocol, edges, mode="mixed", depth=2):
        if mode not in ("direct","prerequisite","mixed"):
            raise ValueError("unknown reference mode")
        self.sim=sim
        self.mode=mode
        self.edges=tuple(edges)
        self.depth=depth
        self.links=torch.zeros((len(sim.kcs),len(sim.questions)),device=sim.device,dtype=torch.bool)
        qi={q:i for i,q in enumerate(sim.questions)}
        for k,qs in protocol["practice_by_kc"].items():
            if k in sim.ki:
                self.links[sim.ki[k],[qi[q] for q in qs]]=True

    def prepare(self, goal):
        pre=torch.zeros_like(goal)
        for i,row in enumerate(goal.cpu().tolist()):
            targets={k for k,flag in zip(self.sim.kcs,row) if flag}
            ks=prerequisite_closure(targets,self.edges,self.depth)
            pre[i,[self.sim.ki[k] for k in ks if k in self.sim.ki]]=True
        return pre

    @torch.no_grad()
    def choose(self, diag, goal, pre, tried, step, horizon, uniforms):
        if not 0<=step<horizon or horizon<1:
            raise ValueError("invalid step")
        use_pre=self.mode=="prerequisite" or (self.mode=="mixed" and step<horizon//2)
        desired=pre if use_pre else goal
        links=self.links.float()
        weights=(1-diag)*desired
        score=weights@links
        mask=(desired.float()@links)>0
        fallback=~mask.any(1)
        if fallback.any():
            mask[fallback]=(goal[fallback].float()@links)>0
            score[fallback]=((1-diag[fallback])*goal[fallback])@links
        if not mask.any(1).all():
            raise ValueError("no target-linked practice resource")
        fresh=mask & ~tried
        mask=torch.where(fresh.any(1,keepdim=True),fresh,mask)
        score=score.masked_fill(~mask,-torch.inf)
        ties=score==score.max(1,keepdim=True).values
        if uniforms.shape!=(diag.shape[0],) or not torch.isfinite(uniforms).all() or (uniforms<0).any() or (uniforms>=1).any():
            raise ValueError("invalid tie uniforms")
        rank=(uniforms*ties.sum(1)).long()+1
        return (ties & (ties.long().cumsum(1)==rank[:,None])).long().argmax(1)

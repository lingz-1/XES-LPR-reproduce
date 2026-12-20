from pathlib import Path
import json,csv,itertools,sys,re,math,collections
import numpy as np
sys.stdout.reconfigure(encoding='utf8')
out=Path(__file__).resolve().parent
root=out.parents[2]
data=root/'processed/data'
def read(p):return p.read_text(encoding='utf-8-sig')
def save(file,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
meta={}
for i in [1,2]:
    for r in csv.DictReader(read(data/f'graph/ability_graph_v3_batch0{i}/annotations.csv').splitlines(keepends=True)):
        meta[r['question_id']]=r
meta={q:r for q,r in meta.items() if r['status']=='纳入'}
import torch,hashlib,tempfile,random,time
from torch import nn
proj=out.parents[1]
kt=root/'kt-experiment'
td=proj/'artifacts/tasks/v2_qdkt_window'
sys.path[:0]=[str(proj),str(proj/'scripts'),str(kt/'src')]
from qdkt_adapter import load_adapter
from src.environment.task_loader import load_tasks
from src.environment.lpr_env import LPREnv
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
H,B,N=20,32,64
seeds=[42,43,44]
start=time.time()
def log(*a):print(round(time.time()-start,1),*a,flush=True)
def get_adapter():
    lock=json.loads(read(td/'resource_lock.json'))
    sha={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (kt/'src').glob('*.py')}
    for k,v in lock['kt_source_sha256'].items():
        assert sha[k]==v,k
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        (Path(tmp)/'resource_lock.json').write_text(json.dumps(dict(lock,kt_source_sha256=sha)),encoding='utf8')
        ad,_=load_adapter(kt,tmp,'cpu')
    return ad
def encode(ad,records):
    cache={}
    bylen=collections.defaultdict(list)
    for i,r in enumerate(records):bylen[len(r.questions)].append(i)
    for g in bylen.values():
        for j in range(0,len(g),128):
            ix=g[j:j+128]
            qs=torch.tensor([[ad.mapping[q] if q in ad.eligible else ad.unk for q in records[i].questions] for i in ix])
            rs=torch.tensor([records[i].responses for i in ix])
            st=ad.model.update(qs,rs)
            for l,i in enumerate(ix):cache[i]=torch.stack([s[0,l] for s in st])
    return torch.stack([cache[i] for i in range(len(records))])
class Simulator:
    @torch.no_grad()
    def __init__(self,ad,split):
        self.ad=ad
        self.tasks=load_tasks(kt,td,'lpr_'+split)
        self.states=encode(ad,self.tasks)
        self.Q=list(ad.questions)
        assert len(self.Q)==7545
        self.act=torch.tensor([ad.mapping[q] for q in self.Q])
        self.ks=[k for k in ad.kcs if ad.probes[k]]
        self.ki={k:i for i,k in enumerate(self.ks)}
        self.ix=torch.tensor([ad.mapping[q] for k in self.ks for q in ad.probes[k]])
        self.counts=torch.tensor([len(ad.probes[k]) for k in self.ks])
        self.dest=torch.repeat_interleave(torch.arange(len(self.ks)),self.counts)
        self.goal=torch.zeros(len(self.tasks),len(self.ks),dtype=torch.bool)
        for i,t in enumerate(self.tasks):self.goal[i,[self.ki[k] for k in t.targets]]=True
        self.before=torch.tensor([t.initial_mastered_count for t in self.tasks])
        self.num=self.goal.sum(1)
        self.init=torch.cat([self.diagnose(self.probs(self.states[j:j+128])) for j in range(0,len(self.tasks),128)])
        assert torch.equal(((self.init>=.5)&self.goal).sum(1),self.before)
        assert (self.before<self.num).all()
        for i,r in enumerate(self.tasks):
            assert all(abs(self.init[i,self.ki[k]].item()-p)<1e-5 for k,p in r.initial_target_proxy)
        log(split,len(self.tasks),len(set(t.student_id for t in self.tasks)),self.num.min().item(),self.num.float().mean().item())
    def probs(self,state):
        return self.ad.model.head(state[:,0]).sigmoid()
    def diagnose(self,p):
        return torch.zeros(len(p),len(self.ks),dtype=torch.float64).index_add_(1,self.dest,p[:,self.ix].double())/self.counts
    def step(self,state,a,uniform=None):
        q=self.act[a]
        px=self.probs(state).gather(1,q[:,None]).squeeze(1)
        y=(px>=.5).long() if uniform is None else (uniform<px.double()).long()
        st=self.ad.model.update(q[:,None],y[:,None],tuple(s.unsqueeze(0).contiguous() for s in state.unbind(1)))
        new=torch.stack([s[0] for s in st],dim=1)
        return new,self.diagnose(self.probs(new)),y
class Public:
    def __init__(self,env):
        Q=env.Q;ki=env.ki
        catalog=json.loads(read(data/'questions/question_kc.json'))
        self.history=torch.zeros_like(env.goal)
        for l,t in enumerate(env.tasks):
            for q in t.questions:
                for k in catalog.get(q,[]):
                    if k in ki:self.history[l,ki[k]]=True
        self.primary=torch.tensor([ki[catalog[q][0]] for q in Q])
        ids=[j for j,q in enumerate(Q) if len(catalog[q])>1]
        self.multi=torch.tensor(ids)
        self.midx=torch.tensor([ki[k] for j in ids for k in catalog[Q[j]]])
        self.mcounts=torch.tensor([len(catalog[Q[j]]) for j in ids])
        self.mdest=torch.repeat_interleave(torch.arange(len(ids)),self.mcounts)
        tags=torch.tensor([[float(meta.get(q,{}).get(a)=='核心') for a in sorted(a for a in next(iter(meta.values())) if a.startswith('A'))] for q in Q])
        assert tags.shape==(7545,8)
        self.tags=tags
        profile=torch.zeros(len(ki),8)
        for k,i in ki.items():
            ix=[j for j,q in enumerate(Q) if q in meta and k in catalog[q]]
            if ix:profile[i]=tags[ix].mean(0)
        self.profile=profile
        self.covered=profile.sum(1)>0
        self.hit=self.project(env.goal.float()).gt(0)
        self.fam=self.project(self.history.float()).gt(0)
        self.count=(env.goal&self.covered).sum(1)
        self.match=(env.goal.float()@profile@tags.T)
        self.match=self.match/self.match.amax(1,keepdim=True).clamp_min(1e-8)
        log('usable labelled questions, core, KCs, covered windows',sum(q in meta for q in Q),int((tags.sum(1)>0).sum()),int(self.covered.sum()),int((self.count>0).sum()))
    def project(self,k):
        out=k[:,self.primary]
        out[:,self.multi]=torch.zeros(len(k),len(self.multi)).index_add_(1,self.mdest,k[:,self.midx])/self.mcounts
        return out
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(7,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,9))
        self.critic=nn.Sequential(nn.Linear(7,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.orthogonal_(self.actor[-1].weight,.02)
        nn.init.zeros_(self.actor[-1].bias)
    def forward(self,obs,f):
        return torch.bmm(self.actor(obs)[:,None],f).squeeze(1),self.critic(obs).squeeze(1)
@torch.no_grad()
def play(env,pub,ids,net,ability,train=False,uniforms=None,draw=None):
    goal=env.goal[ids];num=env.num[ids]
    s=env.states[ids];diag=env.init[ids]
    m=(goal*diag).sum(1)/num
    start_m=m.clone()
    hit=pub.hit[ids].float();fam=pub.fam[ids].float()
    match=pub.match[ids] if ability else torch.zeros_like(hit)
    tried=torch.zeros_like(hit)
    last=torch.zeros(len(ids))
    r=[];trace=[];path=[];ans=[]
    if train:fbuf=torch.empty(H,len(ids),9,len(env.Q))
    for step in range(H):
        weak=goal&(diag<.5)
        obs=torch.stack([m.float(),weak.sum(1)/num,diag.mean(1).float(),diag.std(1).float(),last,torch.full_like(last,step/H),num.float().log()/4],1)
        kc=pub.project(diag.float())
        weakhit=pub.project(weak.float()).gt(0).float()
        f=torch.stack([hit,fam,kc,weakhit,hit*kc,tried,match,match*hit,match*weakhit],1)
        logits,v=net(obs,f)
        if train:
            lp=logits.log_softmax(1)
            a=torch.multinomial(lp.exp(),1).squeeze(1)
            fbuf[step].copy_(f)
            trace.append((obs,a,lp.gather(1,a[:,None])[:,0],v))
        elif draw is not None:
            a=torch.multinomial(logits.softmax(1),1,generator=draw).squeeze(1)
        else:a=logits.argmax(1)
        tried.scatter_(1,a[:,None],1.)
        s,diag,y=env.step(s,a,None if uniforms is None else uniforms[:,step])
        path.append(a);ans.append(y)
        last=y.float()
        nxt=(diag*goal).sum(1)/num
        r.append((nxt-m).float())
        m=nxt
    final=((diag>=.5)&goal).sum(1)
    ep=(final-env.before[ids]).double()/(num-env.before[ids])
    assert torch.isfinite(ep).all()
    if not train:
        actions=torch.stack(path,1)
        answers=torch.stack(ans,1)
        weak0=goal&(env.init[ids]<.5)
        wg=((diag-env.init[ids])*weak0).sum(1)/weak0.sum(1)
        return torch.stack([ep,m-start_m,answers.float().mean(1),hit.gather(1,actions).mean(1),pub.match[ids].gather(1,actions).gt(0).float().mean(1),1-tried.sum(1)/H,(num==final).float(),wg],1),actions,answers
    adv=[];carry=0;future=0
    for j in reversed(range(H)):
        carry=r[j]+future-trace[j][-1]+.95*carry
        adv.append(carry);future=trace[j][-1]
    obs,a,lp,v=[torch.cat(z) for z in zip(*trace)]
    gae=torch.cat(adv[::-1])
    return (obs,fbuf.flatten(0,1),a,lp,(gae-gae.mean())/(gae.std()+1e-8),gae+v),float(ep.mean()),float((m-start_m).mean())
def train(env,pub,seed,ability):
    torch.manual_seed(seed)
    net=Policy()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    sampler=torch.Generator().manual_seed(seed+777)
    hist=[]
    for i in range(N):
        ids=torch.randint(len(env.tasks),(B,),generator=sampler)
        buf,ep,gain=play(env,pub,ids,net,ability,True)
        vals=[]
        for _ in range(3):
            for ix in torch.randperm(B*H).split(160):
                obs,f,act,old,adv,ret=[t[ix] for t in buf]
                logits,v=net(obs,f)
                lp=logits.log_softmax(1)
                entropy=-(lp.exp()*lp).sum(1).mean()
                ratio=(lp.gather(1,act[:,None]).squeeze(1)-old).exp()
                policy=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                loss=policy+.5*(ret-v).square().mean()-.005*entropy
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
                opt.step()
                vals.append([float(loss.detach()),float(entropy.detach()),float(((ratio-1).abs()>.2).float().mean())])
        del buf
        loss,entropy,clip=np.mean(vals,0)
        hist.append(dict(update=i+1,ep=ep,gain=gain,loss=loss,entropy=entropy,clip=clip))
        if i in [0,15,31,63]:log(seed,ability,i+1,round(ep,3),round(gain,4),round(entropy,3))
    tag=f'{seed}_{int(ability)}'
    save('training_'+tag+'.csv',hist)
    torch.save(net.state_dict(),out/('actor_critic_'+tag+'.pt'))
if __name__=='__main__':
    env=Simulator(get_adapter(),'train')
    pub=Public(env)
    for seed in seeds:
        for ability in (False,True):train(env,pub,seed,ability)

from prefix import *
from annotate import read,save,items
@torch.no_grad()
def run():
 e=Simulator(get_adapter(),'valid')
 results=[]
 lookup={int(q):i for i,q in enumerate(e.Q)}
 for fb in ['threshold','bernoulli']:
    store=np.load(o/(fb+'.npz'))
    for m in ['old','expanded']:
        plan={}
        for d in read(o/f'plan_{m}.csv'):plan.setdefault(int(d['window']),[]).append(lookup[int(d['match'])])
        rows=[]
        for d in read(o/f'{m}_{fb}.csv'):
            j=int(d['window']); r=int(d['rep']); n=int(d['steps'])
            if n==0:continue
            seq=store['paths'][r,j].copy()
            alt=seq.copy();alt[-n:]=plan[j]
            exclude={k for a in set(seq)|set(alt) for k in items[int(e.Q[a])]['kc_ids']}
            v=e.init[j].numpy()
            pool=np.array([i for i,k in enumerate(e.ks) if k not in exclude and k not in e.tasks[j].targets],int)
            goals=np.where(e.goal[j].numpy())[0]
            pairs=[]
            for i in goals:
                k=pool[np.argmin(abs(v[pool]-v[i]))]
                if abs(v[k]-v[i])<=.02:pairs.append((i,k))
            if pairs:rows.append((j,r,seq,alt,pairs,float(d['match']),float(d['kc'])))
        unif=torch.stack([draws(e.tasks,s) for s in seeds])
        delta=np.zeros((len(e.tasks),3))
        for pos in range(0,len(rows),128):
            batch=rows[pos:pos+128]
            ids=torch.tensor([b[0] for b in batch]*2)
            reps=torch.tensor([b[1]//3 for b in batch]*2)
            paths=torch.tensor(np.stack([b[k] for k in [2,3] for b in batch]))
            state=e.states[ids]
            for h in range(20):
                q=e.act[paths[:,h]]
                px=(e.ad.model.head.weight[q]*state[:,0]).sum(1)+e.ad.model.head.bias[q]
                y=(px>=0).long() if fb=='threshold' else (unif[reps,ids,h]<px.sigmoid().double()).long()
                st=e.ad.model.update(q[:,None],y[:,None],tuple(s.unsqueeze(0).contiguous() for s in state.unbind(1)))
                state=torch.stack([s[0] for s in st],dim=1)
            diag=e.diagnose(e.probs(state))
            ep=(((diag>=.5)&e.goal[ids]).sum(1)-e.before[ids]).double()/(e.num[ids]-e.before[ids])
            assert np.max(abs(ep.numpy()-np.array([b[k] for k in [6,5] for b in batch])))<1e-6
            change=(diag[len(batch):]-diag[:len(batch)]).numpy()
            for (j,r,seq,alt,pairs,a,b),diff in zip(batch,change):
                g,c=zip(*pairs)
                x,y=diff[list(g)].mean(),diff[list(c)].mean()
                delta[j]+=np.array([x,y,x-y])/9
        _,inv=np.unique([t.student_id for t in e.tasks],return_inverse=True)
        w=np.random.default_rng(821).multinomial(max(inv)+1,np.full(max(inv)+1,1/(max(inv)+1)),3000)[:,inv]
        lo,hi=np.quantile((w@delta[:,2])/w.sum(1),[.025,.975])
        d=dict(feedback=fb,mode=m,runs=len(rows),goal=delta[:,0].mean(),control=delta[:,1].mean(),difference=delta[:,2].mean(),lo=lo,hi=hi)
        print(d,flush=True)
        results.append(d)
 save('specificity.csv',results)
if __name__=='__main__':run()

from prefix import *
from annotate import read,items,save
import json
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
tree=json.loads((o.parents[3]/'kc/kc_structure.json').read_text(encoding='utf8'))
routes=defaultdict(set)
def visit(node,path=()):
    path=path+(node['name'],)
    if 'kc_id' in node:routes[str(node['kc_id'])].add(path)
    for c in node.get('children',[]):visit(c,path)
for root in tree['tree']:visit(root)
related=defaultdict(set)
for row in items.values():
    for k in row['kc_ids']:related[k].update(row['kc_ids'])
def paths(e):
    lookup={int(q):i for i,q in enumerate(e.Q)}
    for fb in ['threshold','bernoulli']:
        store=np.load(o/(fb+'.npz'))
        orig=store['paths']
        yield fb,'kc',orig,store['results'][:,:,0]
        for m in ['old','expanded']:
            plan=defaultdict(list)
            for d in read(o/f'plan_{m}.csv'):plan[int(d['window'])].append(lookup[int(d['match'])])
            alt=orig.copy()
            ep=store['results'][:,:,0].copy()
            for d in read(o/f'{m}_{fb}.csv'):
                j,r,n=map(int,[d['window'],d['rep'],d['steps']])
                if n:alt[r,j,-n:]=plan[j]
                ep[r,j]=float(d['match'])
            yield fb,m,alt,ep
def match(e,exp):
    used=defaultdict(set)
    labels=[items[int(q)]['kc_ids'] for q in e.Q]
    for _,_,seq,_ in exp:
        for j in range(len(e.tasks)):
            for a in seq[:,j].flat:used[j].update(labels[a])
    assert all(routes[k] for k in e.ks)
    sets={};log=[]
    for name in ['module','family','probe']:
        strict=name!='family'
        counts=np.array([len(e.ad.probes[k]) for k in e.ks])
        def branches(k):
            return {p[:2] if strict else p[:min(3,max(2,len(p)-1))] for p in routes[k]}
        for j,t in enumerate(e.tasks):
            g=np.where(e.goal[j].numpy())[0]
            forbid=set(t.targets)|used[j]
            for k in t.targets:forbid.update(related[k])
            domains=set().union(*(branches(k) for k in t.targets))
            c=np.array([i for i,k in enumerate(e.ks) if k not in forbid and not branches(k)&domains and all(p[0] not in ['七大能力','思想','数学思想'] for p in routes[k])],int)
            if len(c)<len(g):continue
            v=e.init[j].numpy()
            gap=abs(v[g,None]-v[c])
            mismatch=(v[g,None]>=.5)!=(v[c]>=.5)
            cost=gap+100*(gap>.02)+10000*mismatch
            if name=='probe':
                cost+=abs(np.log(counts[g,None]/counts[c]))
            a,b=linear_sum_assignment(cost)
            if mismatch[a,b].any():continue
            x=c[b]
            assert len(set(x))==len(g) and not set(g)&set(x)
            err=gap[a,b]
            sets[name,j]=(g,x,err.max())
            log.append(dict(rule=name,window=j,student=t.student_id,original=' '.join(e.ks[i] for i in g),replacement=' '.join(e.ks[i] for i in x),weak=int((v[g]<.5).sum()),max_gap=err.max(),mean_gap=err.mean()))
        print(name,len([1 for k,j in sets if k==name]),[sum(k==name and z[2]<=cut for (k,j),z in sets.items()) for cut in [.01,.02,.05,.1]],flush=True)
    save('swap_sets.csv',log)
    return sets
@torch.no_grad()
def replay(e,fb,seq,base):
    unif=torch.stack([draws(e.tasks,s) for s in seeds])
    n=len(e.tasks)
    out=[]
    for ii in torch.arange(n*9).split(256):
        ids=ii%n
        actions=torch.tensor(seq.reshape(-1,20)[ii.numpy()])
        st=e.states[ids]
        for h in range(20):
            q=e.act[actions[:,h]]
            px=(e.ad.model.head.weight[q]*st[:,0]).sum(1)+e.ad.model.head.bias[q]
            y=(px>=0).long() if fb=='threshold' else (unif[ii//(3*n),ids,h]<px.sigmoid().double()).long()
            state=e.ad.model.update(q[:,None],y[:,None],tuple(s.unsqueeze(0).contiguous() for s in st.unbind(1)))
            st=torch.stack([s[0] for s in state],dim=1)
        diag=e.diagnose(e.probs(st))
        ep=(((diag>=.5)&e.goal[ids]).sum(1)-e.before[ids]).double()/(e.num[ids]-e.before[ids])
        assert np.max(abs(ep.numpy()-base.ravel()[ii.numpy()]))<1e-6
        out.append(diag.numpy())
    return np.concatenate(out).reshape(9,n,-1)
def main():
    e=Simulator(get_adapter(),'valid')
    exp=list(paths(e));sets=match(e,exp)
    if '--sets' in sys.argv:return
    rows=[]
    for fb,m,seq,base in exp:
        end=replay(e,fb,seq,base)
        for (rule,j),(g,x,err) in sets.items():
            v=e.init[j].numpy()
            w=(v[g]<.5).sum()
            a=base[:,j]
            b=((end[:,j,x]>=.5).sum(1)-(v[x]>=.5).sum())/w
            for r in range(9):
                rows.append(dict(rule=rule,window=j,student=e.tasks[j].student_id,rep=r,policy=m,feedback=fb,gap=err,weak=w,ep=a[r],swap=b[r],gain=(end[r,j,g]-v[g]).mean(),swap_gain=(end[r,j,x]-v[x]).mean()))
        print(fb,m,'verified',base.size,flush=True)
    save('swap_paths.csv',rows)
if __name__=='__main__':main()

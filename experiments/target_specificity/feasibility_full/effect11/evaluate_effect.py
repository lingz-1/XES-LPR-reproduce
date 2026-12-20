from prefix import *
from annotate import A,E,items,save,read
from collections import defaultdict,Counter
import itertools,json,random
stat=json.loads((o.parents[3]/'questions/difficulty/train/question_difficulty_train.json').read_text(encoding='utf8'))
pool={q:int(items[q]['kc_ids'][0]) for q in A if A[q]!='0' and len(items[q]['kc_ids'])==1 and stat[str(q)]['response_count']>=20}
rate={q:stat[str(q)]['correct_rate'] for q in pool}
B=defaultdict(list)
for q,k in sorted(pool.items()):B[k].append(q)
D=defaultdict(set)
for r in E:D[int(r['source']),int(r['target']),r['role']].add(int(r['q']))
def links(mode):
    L=defaultdict(list)
    for g,ts in B.items():
        for k,qs in B.items():
            if k==g or len(qs)<2:continue
            if mode=='old':qs=[q for q in qs if q<700]
            if mode=='11' and (k,g,'s') not in D:continue
            for z in ts:
                if mode=='11' and z not in D[k,g,'t']:continue
                if len(A[z])>1 or (mode=='old' and z>=700):continue
                src=[q for q in qs if mode!='11' or q in D[k,g,'s']]
                for x in src:
                    if A[z] not in A[x]:continue
                    for y in src:
                        if A[z] in A[y] or abs(rate[x]-rate[y])>.10:continue
                        L[g].append((k,z,x,y))
    return L
def plan(env,mode):
    L=links(mode)
    print(mode,'goals',len(L),'directions',len({(k,g) for g,v in L.items() for k,*_ in v}),flush=True)
    rows=[]
    for j,t in enumerate(env.tasks):
        hist=set(map(int,t.questions))
        hk={int(k) for q in hist if q in items for k in items[q]['kc_ids']}
        goals=set(map(int,t.targets))
        init={int(k):v for k,v in t.initial_target_proxy}
        opts=[]
        for g in sorted(goals):
            if init[g]>=.5:continue
            for k,z,x,y in L[g]:
                if k not in hk-goals or {x,y,z}&hist:continue
                opts.append((init[g],abs(rate[x]-rate[y]),-stat[str(z)]['response_count'],g,k,z,x,y))
        used=set();chosen=[]
        for _,_,_,g,k,z,x,y in sorted(opts):
            if used&{x,y}:continue
            used.update([x,y])
            chosen.append((g,k,z,x,y))
            if len(chosen)==3:break
        if chosen:rows.append((j,chosen))
    print(mode,'planned',len(rows),Counter(len(v) for _,v in rows),flush=True)
    return rows
@torch.no_grad()
def run():
 e=Simulator(get_adapter(),'valid')
 plans={m:plan(e,m) for m in ['11','expanded','old']}
 for m,rs in plans.items():
    if rs:save('plan_'+m+'.csv',[dict(window=j,goal=g,source=k,reference=z,match=x,alternative=y,tag='A'+A[z],gap=abs(rate[x]-rate[y])) for j,v in rs for g,k,z,x,y in v])
 if '--plan' in sys.argv:return
 lookup={int(q):i for i,q in enumerate(e.Q)}
 for fb in ['threshold','bernoulli']:
    store=np.load(o/(fb+'.npz'))
    paths=store['paths'];base=store['results']
    assert abs(base[:,:,0].mean()-({'threshold':.376929872,'bernoulli':.01863933}[fb]))<1e-5
    print('baseline',fb,base.mean((0,1)),flush=True)
    for mode,rows in plans.items():
        if not rows:continue
        data=[]
        for r in range(9):
            u=None if fb=='threshold' else draws(e.tasks,seeds[r//3])
            # Evaluate all coin flips exactly, conditional on the fixed KC prefix.
            batch=[]
            for j,actions in rows:
                prefix=paths[r,j,:20-len(actions)]
                seen={int(e.Q[i]) for i in prefix}
                if any(seen&{z,x,y} for g,k,z,x,y in actions):continue
                for coins in itertools.product([0,1],repeat=len(actions)):
                    suffix=[lookup[a[3+c]] for a,c in zip(actions,coins)]
                    batch.append((j,list(prefix)+suffix,sum(coins),len(actions)))
            scores=defaultdict(list)
            for l in range(0,len(batch),256):
                pack=batch[l:l+256]
                ids=torch.tensor([x[0] for x in pack])
                paths0=torch.tensor([x[1] for x in pack])
                state=e.states[ids]
                for h in range(20):
                    q=e.act[paths0[:,h]]
                    px=(e.ad.model.head.weight[q]*state[:,0]).sum(1)+e.ad.model.head.bias[q]
                    y=(px>=0).long() if u is None else (u[ids,h]<px.sigmoid().double()).long()
                    st=e.ad.model.update(q[:,None],y[:,None],tuple(s.unsqueeze(0).contiguous() for s in state.unbind(1)))
                    state=torch.stack([s[0] for s in st],dim=1)
                diag=e.diagnose(e.probs(state))
                ep=(((diag>=.5)&e.goal[ids]).sum(1)-e.before[ids]).double()/(e.num[ids]-e.before[ids])
                gain=((diag-e.init[ids])*e.goal[ids]).sum(1)/e.num[ids]
                for (j,_,_,_),v in zip(pack,torch.stack([ep,gain],1).tolist()):scores[j].append(v)
            for j,acts in rows:
                b=base[r,j];v=np.array(scores[j]) if j in scores else b[None,:]
                row=dict(window=j,student=e.tasks[j].student_id,rep=r,steps=len(acts) if j in scores else 0)
                for name,vec in [('kc',b),('match',v[0]),('shuffle',v.mean(0)),('miss',v[-1])]:
                    row[name]=vec[0];row[name+'_gain']=vec[1]
                data.append(row)
        save(f'{mode}_{fb}.csv',data)
        report(data,mode,fb)
        if mode=='expanded':
            for j in [rows[h][0] for h in range(0,len(rows),35)]:
                for r in [0,4,8]:
                    seq=paths[r,j].copy()
                    acts=dict(rows)[j]
                    d=next(d for d in data if d['rep']==r and d['window']==j)
                    if d['steps']:seq[-len(acts):]=[lookup[a[3]] for a in acts]
                    st=e.states[j:j+1]
                    u=None if fb=='threshold' else draws(e.tasks,seeds[r//3])
                    for h,q in enumerate(seq):
                        st,diag,_=e.step(st,torch.tensor([q]),None if u is None else u[j:j+1,h])
                    val=(((diag[0]>=.5)&e.goal[j]).sum()-e.before[j]).double()/(e.num[j]-e.before[j])
                    assert abs(val.item()-d['match'])<1e-7
            print('paired simulator replay OK',fb)
def report(data,mode,fb):
 keys=['kc','match','shuffle','miss']
 values=np.array([[float(d[k+s]) for s in ['','_gain'] for k in keys] for d in data])
 v=values.reshape(9,-1,8).mean(0)
 users=np.array([d['student'] for d in data[:len(v)]])
 print(mode,fb,len(v),len(set(users)),v.mean(0),'steps',np.mean([float(d['steps']) for d in data]),flush=True)
 _,inv=np.unique(users,return_inverse=True)
 rng=np.random.default_rng(821)
 w=rng.multinomial(max(inv)+1,np.full(max(inv)+1,1/(max(inv)+1)),3000)[:,inv]
 for b in [0,2,3]:
    diff=v[:,1]-v[:,b]
    print(keys[b],diff.mean(),np.quantile(w@diff/w.sum(1),[.025,.975]),'wins ties losses',sum(diff>1e-9),sum(abs(diff)<=1e-9),sum(diff< -1e-9),flush=True)
if __name__=='__main__':run()

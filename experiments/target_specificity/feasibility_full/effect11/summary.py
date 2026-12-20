from annotate import *
import numpy as np
from collections import defaultdict
out=[]
U=[r['student_id'] for r in json.load(open(o.parents[5]/'XES-LPR-reproduce/artifacts/tasks/v2_qdkt_window/lpr_valid_tasks.json',encoding='utf8')) if r['status']=='eligible']
_,inv=np.unique(U,return_inverse=True)
rng=np.random.default_rng(821)
w=rng.multinomial(max(inv)+1,np.full(max(inv)+1,1/(max(inv)+1)),3000)[:,inv]
def report(fb,k,v,b,mask):
 x=(v-b)[mask]
 a=w[:,mask]
 ci=np.quantile((a@x)/a.sum(1),[.025,.975])
 d=dict(feedback=fb,group=k,n=len(x),base=b[mask].mean(),value=v[mask].mean(),delta=x.mean(),lo=ci[0],hi=ci[1])
 print(*[round(float(f),5) if isinstance(f,np.floating) else f for f in d.values()])
 out.append(d)
for fb in ['threshold','bernoulli']:
 base=np.load(o/(fb+'.npz'))['results'][:,:,0].mean(0)
 mask=np.ones(len(base),bool)
 vec={};seen={};pl={}
 for m in ['old','expanded']:
    tab=read(o/f'{m}_{fb}.csv')
    ix=[int(d['window']) for d in tab if d['rep']=='0']
    assert all(str(U[int(d['window'])])==d['student'] for d in tab)
    seen[m]=np.isin(np.arange(len(base)),ix)
    pl[m]=defaultdict(list)
    for d in read(o/f'plan_{m}.csv'):pl[m][int(d['window'])].append(int(d['match']))
    counts=Counter(q for qs in pl[m].values() for q in qs)
    print(m,counts.most_common(8))
    for key in ['match','shuffle','miss']:
        v=base.copy()
        v[ix]=np.array([float(d[key]) for d in tab]).reshape(9,-1).mean(0)
        vec[m,key]=v
        report(fb,m+key,v,base,mask)
    report(fb,m+'-shuffle',vec[m,'match'],vec[m,'shuffle'],mask)
    top={q for q,n in counts.most_common(3)}
    report(fb,m+' exclude top3',vec[m,'match'],base,np.array([j in ix and not top.intersection(pl[m][j]) for j in range(len(base))]))
 a,b=vec['expanded','match'],vec['old','match']
 report(fb,'expanded-old',a,b,mask)
 changed=np.array([pl['expanded'][j]!=pl['old'][j] for j in range(len(base))])
 report(fb,'changed shared plans',a,b,changed&seen['old'])
 report(fb,'expanded only',a,b,~seen['old']&seen['expanded'])
save('summary.csv',out)

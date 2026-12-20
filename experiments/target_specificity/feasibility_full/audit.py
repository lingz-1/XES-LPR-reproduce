from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import csv,json,re,sys
import numpy as np
sys.stdout.reconfigure(encoding="utf8")
out=Path(__file__).resolve().parent
root=out.parents[4]
db=root/'processed/data'
kt=root/'kt-experiment/artifacts/data'
art=root/'XES-LPR-reproduce/artifacts'
def lines(p):
    with p.open(encoding='utf-8-sig') as f: yield from map(json.loads,f)
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
items={int(r['question_id']):r for r in lines(db/'questions/items.jsonl')}
stat=load(db/'questions/difficulty/train/question_difficulty_train.json')
names={int(r['kc_id']):r['name'] for r in load(db/'kc/kc_index.json')}
cat={int(r['q']) for r in read(art/'ppo20_qdkt_v2/catalog.csv')}
ann={int(r['question_id']):r for r in read(out.parent/'annotations.csv')}
single={q:int(i['kc_ids'][0]) for q,i in items.items() if len(i['kc_ids'])==1}
K={q:k for q,k in single.items() if stat[str(q)]['response_count']>=20 and (q not in ann or ann[q]['status']=='正常')}
sig={q:re.sub(r'[\W_0-9]+','',items[q]['question']) for q in K}
by=defaultdict(set)
for q,k in K.items():by[k].add(q)
A={q:tuple(a[:2] for a,v in r.items() if a.startswith('A') and v=='核心') for q,r in ann.items() if q in K}
pure={q:a[0] for q,a in A.items() if len(a)==1}
def ns(qs):return len({sig[q] for q in qs if len(sig[q])>=5})
print('items catalog annotated single >=20 usable catalog_missing KC core',len(items),len(cat),len(ann),len(single),sum(stat[str(q)]['response_count']>=20 for q in single),len(K),len(K.keys()-cat),len(by),sum(map(bool,A.values())))
print('capacity',[(n,sum(len(s)>=n for s in by.values()),sum(ns(s)>=n for s in by.values())) for n in [5,10,20,30]])
cells={k:Counter(pure[q] for q in s if q in pure) for k,s in by.items()}
pairs=defaultdict(list)
for k,c in cells.items():
    for ab in combinations(sorted(c),2):pairs[ab].append(k)
print('replicated',[(ab,ks) for ab,ks in pairs.items() if len(ks)>1])
# Goal windows: only count previously unseen, directly observed target questions.
W=Counter()
wm={(str(r['uid']),str(r['source_row'])):r for r in lines(kt/'lpr_valid_windows.jsonl')}
windows=[]
for t in load(art/'tasks/v2_qdkt_window/lpr_valid_tasks.json'):
    if t['status']!='eligible':continue
    r=wm[str(t['student_id']),str(t['source_row'])]
    h,b=t['history_end'],t['target_start']
    qs=list(map(int,r['questions'].split(',')[:t['window_length']]))
    goals=set(map(int,t['targets']))
    weak={k for k in goals if t['initial_target_proxy'][str(k)]<.5}
    unseen=(set(qs[b:])-set(qs[:b]))&K.keys()
    potential={K[q] for q in unseen if q not in A or A[q]}&weak
    direct={K[q] for q in unseen if A.get(q)}&weak
    W.update(potential)
    past=set(qs[:h])
    sources={K[q] for q in past if q in K}-goals
    def capacity(k):
        labels=[set(A[q]) for q in unseen if K[q]==k and A.get(q)]
        return any(any(any(a.intersection(A[i]) for i in s) and any(not a.intersection(A[i]) for i in s) for s in pools) for a in labels)
    pools=[{i for i in by[j]-past if A.get(i)} for j in sources]
    windows.append((len(direct),len(potential),sum(capacity(k) for k in direct)))
print('windows total direct potential same-source',len(windows),[(sum(x>=1 for x in col),sum(x>=2 for x in col)) for col in zip(*windows)])
size=max(names)+1
day=86400000
def scan(split):
    C=np.zeros((4,size,size),dtype=np.int32)
    rect=Counter()
    users=set()
    nbad=ties=total=0
    for r in lines(kt/f'lpr_{split}_histories.jsonl'):
        assert r['uid'] not in users
        users.add(r['uid'])
        ts=list(map(int,r['timestamps']))
        nbad+=int(any(t>u for t,u in zip(ts,ts[1:])))
        ties+=len(ts)-len(set(ts)); total+=len(ts)
        first={}
        for t,q in sorted(zip(ts,map(int,r['questions']))):
            if q in K and t>0:first.setdefault(q,t)
        g=defaultdict(list);p=defaultdict(list)
        for q,t in first.items():
            g[K[q]].append(t)
            if q in pure:p[K[q],pure[q]].append(t)
        for ab,ks in pairs.items():
            if len(ks)<2:continue
            for s,t in combinations(sorted(ks),2):
                if not all((k,a) in p for k in [s,t] for a in ab):continue
                for i,j in [(s,t),(t,s)]:
                    z=max(p[i,a][0] for a in ab)
                    rect[ab,i,j,'all']+=1
                    if all(any(z<v<=z+30*day for v in p[j,a]) for a in ab):rect[ab,i,j,'after']+=1
        ks=np.array([k for k,v in g.items() if len(v)>=2],dtype=int)
        if len(ks)<2:continue
        ix=np.ix_(ks,ks)
        C[0][ix]+=1
        ends=np.array([g[k][1] for k in ks])[:,None]
        start=np.array([g[k][0] for k in ks])
        C[1][ix]+=ends<start
        # Two new target items after the second distinct source item, within 30 days.
        for j in ks:
            v=np.array(g[j])
            pos=np.searchsorted(v,ends[:,0],side='right')
            ok=(pos+1<len(v)) & (v[np.minimum(pos+1,len(v)-1)]<=ends[:,0]+30*day)
            C[2,ks,j]+=ok
            C[3,ks,j]+=ok & (v[0]<np.array([g[k][0] for k in ks]))
    print(split,len(users),total,nbad,ties,dict(rect))
    return C,users
tr,U=scan('train')
va,V=scan('valid')
assert not U&V
rows=[]
for k,s in sorted(by.items()):
    rows.append(dict(kc=k,name=names[k],eligible=len(s),stem_keys=ns(s),unread=len(s-ann.keys()),pure=str(dict(cells[k])),train2=tr[0,k,k],valid2=va[0,k,k],goal_windows=W[k]))
save('kc',rows)
pool=[k for k in by if ns(by[k])>=10]
edges=[]
for i in pool:
    for j in pool:
        if j==i or not tr[0,i,j]:continue
        d=dict(source=i,source_name=names[i],target=j,target_name=names[j],target_windows=W[j])
        for split,c in [('train',tr),('valid',va)]:
            d.update({split+'_'+key:int(c[n,i,j]) for n,key in enumerate(['both','before_first','post30','pre_post30'])})
        edges.append(d)
edges.sort(key=lambda d:-d['train_pre_post30'])
save('directions',edges)
print('edges',len(edges))
for m in [20,50,100]:
    print(m,[(key,sum(d['train_'+key]>=m for d in edges),sum(d['train_'+key]>=m and d['valid_'+key]>=m//2 for d in edges)) for key in ['both','post30','pre_post30']])
for d in edges[:8]:print(*d.values())
print('anchors')
for i in [32,33,214,257,76,108]:
    print(rows[[r['kc'] for r in rows].index(i)])
    for d in [d for d in edges if d['source']==i or d['target']==i][:3]:print(*d.values())
# Compare separate exposure arms and inspect question concentration in selected panels.
panels=[(214,140,166),(37,32,33),(258,260,257),(43,86,214)]
def panel_edges(t):
    a,b,c=t
    return [(a,b),(a,c),(b,c)] if c!=257 else [(a,c),(b,c)]
detail=[]; arms=[]; joint=[]; shortlist=[]
for split in ['train','valid']:
    obs=defaultdict(Counter); arm=Counter(); groups=Counter()
    for r in lines(kt/f'lpr_{split}_histories.jsonl'):
        first={}
        for ts,q in zip(r['timestamps'],map(int,r['questions'])):
            if q in K and int(ts)>0:first.setdefault(q,int(ts))
        g=defaultdict(list); p=defaultdict(list)
        for q,t in first.items():
            g[K[q]].append((t,q))
            if q in pure:p[K[q],pure[q]].append(t)
        for ab,ks in pairs.items():
            for i in ks:
                for j in ks:
                    if i==j:continue
                    for a in ab:
                        src=p[i,a]
                        if not src:continue
                        z=src[0]
                        alt=p[i,next(x for x in ab if x!=a)]
                        for b in ab:
                            post=[t for t in p[j,b] if z<t<=z+30*day]
                            if post:
                                arm[i,j,a,b,'any']+=1
                                if not alt or min(alt)>min(post):arm[i,j,a,b,'exclusive']+=1
        for panel in panels:
            edges0=panel_edges(panel)
            passed=0
            for i,j in edges0:
                if len(g[i])<2 or not g[j] or g[j][0][0]>=g[i][0][0]:continue
                z=g[i][1][0]
                post=[q for t,q in g[j] if z<t<=z+30*day]
                if len(post)<2:continue
                passed+=1
                obs[i,j,'source'].update(q for t,q in g[i] if t<=z)
                obs[i,j,'target'].update(post)
            groups[panel]+=int(passed==len(edges0))
    for panel in panels:
        joint.append(dict(split=split,panel=str(panel),students_all_edges=groups[panel]))
        for i,j in panel_edges(panel):
            for role in ['source','target']:
                o=obs[i,j,role]
                qs=[q for q,n in o.most_common() if n>=20]
                detail.append(dict(split=split,source=i,target=j,role=role,items=len(o),items20=len(qs),stem20=ns(qs),unread20=len(set(qs)-ann.keys()),pure20=str(dict(Counter(pure[q] for q in qs if q in pure)))))
                if split=='train':
                    for q in qs:shortlist.append(dict(source=i,target=j,role=role,q=q,students=o[q],reviewed=int(q in ann),core=' '.join(A.get(q,()))))
    for ab,ks in pairs.items():
        for i in ks:
            for j in ks:
                if i==j:continue
                for a in ab:
                    for b in ab:
                        arms.append(dict(split=split,pair='-'.join(ab),source=i,target=j,practice=a,test=b,any30=arm[i,j,a,b,'any'],exclusive30=arm[i,j,a,b,'exclusive']))
save('panels',detail)
save('joint',joint)
save('arms',arms)
save('shortlist',shortlist)
print(joint)
for d in detail[:18]:print(*d.values())
for d in arms:
    if d['split']=='valid' and d['pair']=='A3-A5':print(*d.values())
for split in ['train','valid']:
    for key in ['any30','exclusive30']:
        groups=defaultdict(list)
        for d in arms:
            if d['split']==split:groups[d['pair'],d['source'],d['target']].append(d[key])
        print(split,key,sorted([(min(v),k,v) for k,v in groups.items()],reverse=True)[:3])
# Screen all directions with training support before inspecting validation counts.
screen=[d for d in edges if d['train_pre_post30']>=50]
index=defaultdict(list)
for d in screen:index[d['source']].append(d['target'])
freq=defaultdict(Counter)
sensitivity=[]
for split in ['train','valid']:
    counts=Counter()
    for r in lines(kt/f'lpr_{split}_histories.jsonl'):
        g=defaultdict(list);p=defaultdict(list);seen=set()
        for ts,q in zip(r['timestamps'],map(int,r['questions'])):
            t=int(ts)
            if q not in K or q in seen or t<=0:continue
            seen.add(q)
            g[K[q]].append((t,q))
            if q in pure:p[K[q],pure[q]].append(t)
        for i,j in [(76,108),(108,76)]:
            ab=['A3','A5']
            if all(p[k,a] for k in [i,j] for a in ab):
                z=max(p[i,a][0] for a in ab)
                for w in [7,30,90,365,100000]:
                    counts[i,j,w]+=int(all(any(z<t<=z+w*day for t in p[j,a]) for a in ab))
        if split!='train':continue
        for i in index.keys()&g.keys():
            if len(g[i])<2:continue
            z=g[i][1][0]
            for j in index[i]:
                if j not in g or g[j][0][0]>=g[i][0][0]:continue
                post=[q for t,q in g[j] if z<t<=z+30*day]
                if len(post)<2:continue
                freq[i,j,'s'].update(q for t,q in g[i] if t<=z)
                freq[i,j,'t'].update(post)
    for (i,j,w),n in counts.items():sensitivity.append(dict(split=split,source=i,target=j,days=w if w!=100000 else 'all',users=n))
save('sensitivity',sensitivity)
print([tuple(d.values()) for d in sensitivity])
rank=[]; review=[]
for d in screen:
    i,j=d['source'],d['target']
    row=dict(d)
    for role in ['s','t']:
        c=freq[i,j,role]
        for n in [5,10,20]:
            qs=[q for q,v in c.items() if v>=n and (q not in A or q in pure)]
            row[role+str(n)]=ns(qs)
        row[role+'pure']=str(dict(Counter(pure[q] for q in qs if q in pure)))
        for q in sorted(qs,key=lambda q:(-c[q],q)):
            review.append(dict(source=i,target=j,role=role,q=q,students=c[q],pure=pure.get(q,'')))
    rank.append(row)
rank.sort(key=lambda r:-min(r['s20'],r['t20']))
save('screen',rank);save('review',review)
for n in ['5','10','20']:
    for m in [4,6,10]:
        ok=[r for r in rank if min(r['s'+n],r['t'+n])>=m]
        print(n,m,len(ok),sum(r['valid_pre_post30']>=25 for r in ok))
for r in rank[:8]:print(*r.values())

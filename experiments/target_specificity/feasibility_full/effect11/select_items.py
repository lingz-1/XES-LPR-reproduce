from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import csv,json,re,sys
import numpy as np
sys.stdout.reconfigure(encoding="utf8")
out=Path(__file__).resolve().parent
root=out.parents[5]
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
ann={int(r['question_id']):r for r in read(out.parent.parent/'annotations.csv')}
single={q:int(i['kc_ids'][0]) for q,i in items.items() if len(i['kc_ids'])==1}
K={q:k for q,k in single.items() if stat[str(q)]['response_count']>=20 and (q not in ann or ann[q]['status']=='正常')}
sig={q:re.sub(r'[\W_0-9]+','',items[q]['question']) for q in K}
by=defaultdict(set)
for q,k in K.items():by[k].add(q)
A={q:tuple(a[:2] for a,v in r.items() if a.startswith('A') and v=='核心') for q,r in ann.items() if q in K}
pure={q:a[0] for q,a in A.items() if len(a)==1}
def ns(qs):return len({sig[q] for q in qs if len(sig[q])>=5})
screen=[r for r in read(out.parent/'screen.csv') if min(int(r['s10']),int(r['t10']))>=10]
assert len(screen)==11
index=defaultdict(list)
for r in screen:index[int(r['source'])].append(int(r['target']))
day=86400000
freq=defaultdict(Counter)
for split in ['train']:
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

rows=[]
for (i,j,role),c in freq.items():
    for q,v in c.items():
        if v>=10 and (q not in A or q in pure):rows.append(dict(source=i,target=j,role=role,q=q,n=v))
save('eligible',rows)
todo=sorted({r['q'] for r in rows}-ann.keys())
print(len(todo),len(set(r['q'] for r in rows)))
for q in todo:
    i=items[q]
    print(q,i['question'].replace('$',''),str(i['options']) if i['options'] else '',i['answer'],len(i['images']))

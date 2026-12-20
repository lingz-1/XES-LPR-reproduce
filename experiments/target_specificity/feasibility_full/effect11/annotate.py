from pathlib import Path
import csv,json,sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf8')
o=Path(__file__).resolve().parent
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
 with (o/p).open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
old={int(r['question_id']):r for r in read(o.parent.parent/'annotations.csv')}
items={int(r['question_id']):r for r in map(json.loads,open(o.parents[3]/'questions/items.jsonl',encoding='utf8'))}
A={q:''.join(k[1] for k,v in r.items() if k.startswith('A') and v=='核心') or '0' for q,r in old.items() if r['status']=='正常'}
E=read(o/'eligible.csv')
todo={int(r['q']) for r in E}-old.keys()
new={}
for line in (o/'decisions.txt').read_text(encoding='utf8').splitlines():
 a,reason,*ids=line.split()
 for q in map(int,ids):
    assert q not in new,q
    new[q]=dict(question_id=q,core=' '.join('A'+v for v in a if v.isdigit() and v!='0'),status={'x':'待核','0':'无明确核心'}.get(a,'有核心'),reason=reason,question=items[q]['question'])
    if a!='x':A[q]=a
assert todo==new.keys(),(todo-new.keys(),new.keys()-todo)
save('core_review.csv',[new[q] for q in sorted(new)])
if __name__=='__main__':
 print(Counter(r['status'] for r in new.values()))
 for i,j in sorted(set((r['source'],r['target']) for r in E)):
    print(i,j,[dict(Counter(A.get(int(r['q']),'x') for r in E if (r['source'],r['target'],r['role'])==(i,j,k))) for k in 'st'])

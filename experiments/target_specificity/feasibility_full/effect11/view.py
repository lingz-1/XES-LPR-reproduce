import json,csv,re,sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf8')
o=Path(__file__).resolve().parent
todo=sorted({int(r['q']) for r in csv.DictReader(open(o/'eligible.csv',encoding='utf-8-sig')) if int(r['q'])>=700})
items={int(x['question_id']):x for x in map(json.loads,open('processed/data/questions/items.jsonl',encoding='utf8'))}
pics=[]
for q in todo:
 i=items[q]
 if sys.argv[1]=='pics':
    for x in i['images']:pics.append(Path(x['path']).name)
    continue
 if not int(sys.argv[1])<=q<int(sys.argv[2]):continue
 s=i['question']+(''.join(i['options'].values()) if i['options'] else '')+str(i['answer'])
 print(q,re.sub(r'question_\d+-image_\d+','图',re.sub(r'[\s$]','',s)).replace('\\times','×').replace('\\div','÷'))
if pics:
 print(len(pics))
 (o/'picnames.json').write_text(json.dumps(pics))

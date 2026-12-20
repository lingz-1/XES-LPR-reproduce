"""Development calibration only: KT validation was used for checkpoint selection."""
import hashlib
import json
import torch

def build_calibration(data,mapping,support,device,students=128,batch=32,seed=42):
    from pathlib import Path
    from validate_kt import verify_file,read_rows
    data=Path(data)
    if students<1 or batch<1:raise ValueError("positive sample sizes required")
    manifest=json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    for name in ("splits.json","kt_valid_histories.jsonl"):
        verify_file(data,manifest,name)
    splits=json.loads((data/"splits.json").read_text(encoding="utf-8"))["students"]
    flat=[str(u) for group in splits.values() for u in group]
    if len(flat)!=len(set(flat)):raise ValueError("student split overlap")
    allowed=set(map(str,splits["kt_valid"]))
    rows=list(read_rows(data/"kt_valid_histories.jsonl"))
    ids=[str(r["uid"]) for r in rows]
    if len(ids)!=len(set(ids)) or not set(ids)<=allowed:
        raise ValueError("invalid calibration student identities")
    rows.sort(key=lambda r:hashlib.sha256((str(seed)+":"+str(r["uid"])).encode()).hexdigest())
    rows=[r for r in rows if len(r["questions"])>=2][:students]
    eligible=set(support["eligible_question_ids"])
    counts=support["question_counts"]
    unk=max(mapping.values())+1
    batches=[]
    for start in range(0,len(rows),batch):
        chunk=rows[start:start+batch]
        length=max(len(r["questions"]) for r in chunk)
        q=torch.full((len(chunk),length),unk,dtype=torch.long)
        y=torch.zeros_like(q)
        valid=torch.zeros((len(chunk),length-1),dtype=torch.bool)
        groups=torch.zeros_like(valid,dtype=torch.long)
        for i,r in enumerate(chunk):
            qs=r["questions"];rs=r["responses"]
            if len(qs)!=len(rs) or any(v not in (0,1) for v in rs):
                raise ValueError("invalid historical responses")
            q[i,:len(qs)]=torch.tensor([mapping[x] if x in eligible else unk for x in qs])
            y[i,:len(rs)]=torch.tensor(rs)
            for j,x in enumerate(qs[1:]):
                valid[i,j]=x in eligible
                n=counts.get(x,0)
                groups[i,j]=0 if n<5 else 1 if n<20 else 2 if n<100 else 3
        batches.append(tuple(x.to(device) for x in (q,y,valid,groups)))
    if not batches:raise ValueError("empty calibration sample")
    return batches,{"split":"kt_valid","student_ids":[str(r["uid"]) for r in rows],
        "seed":seed,"group_definition":{"0":"<5","1":"5-19","2":"20-99","3":"100+"},
        "limitation":"KT validation was used for checkpoint selection; not independent certification."}

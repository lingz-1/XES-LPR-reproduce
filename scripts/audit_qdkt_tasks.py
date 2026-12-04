"""Audit frozen LPR train/valid tasks; test histories remain unopened."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT=Path(__file__).resolve().parents[1]

def write_once(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=obj:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def stats(values):
    import numpy as np
    if not values:return {"n":0}
    return {"n":len(values),"min":float(min(values)),"max":float(max(values)),
            "mean":float(np.mean(values)),"median":float(np.median(values)),
            "p10":float(np.quantile(values,.1)),"p90":float(np.quantile(values,.9))}

MIN_DISTINCT_KC=20

def window_rows(rows):
    from data_pipeline import parse_row
    for raw in rows:
        source_row=int(raw["source_row"])
        uid,records,padding=parse_row(raw,raw["source_split"],source_row)
        yield {"uid":uid,"source_row":source_row,"source_split":raw["source_split"],
               "padding":padding,"questions":[r["question_id"] for r in records],
               "concepts":[r["kc_ids"] for r in records],"responses":[r["correct"] for r in records]}

def audit(rows,model,mapping,support,probes,actions,device,split):
    import torch
    from lpr_protocol import episode_spec,kc_proxy,evaluate_targets
    from validate_lpr import encode_history,read_state
    eligible=set(support["eligible_question_ids"])
    tasks=[];seen=set();seen_windows=set();reasons=Counter();raw_kcs=Counter();valid_kcs=Counter();active_kcs=Counter()
    lengths=[];target_counts=[];weak_counts=[];initial=[];unknown=total_history=0
    full_counts=[];prefix_counts=[];window_lengths=[];padding_counts=[];eligible_students=set();student_windows=Counter();eligible_student_windows=Counter();weak_kcs=Counter()
    with torch.inference_mode():
        for i,row in enumerate(rows,1):
            uid=str(row["uid"])
            key=(row["source_split"],row["source_row"])
            if key in seen_windows:raise ValueError("duplicate official window "+str(key))
            seen_windows.add(key);seen.add(uid);student_windows[uid]+=1
            full_kcs={str(k) for labels in row["concepts"] for k in labels}
            full_counts.append(len(full_kcs));window_lengths.append(len(row["questions"]));padding_counts.append(row["padding"])
            spec=episode_spec(row,probes,actions)
            qs=spec["history_questions"];rs=spec["history_responses"];targets=spec["targets"]
            raw_kcs.update(spec["raw_targets"]);valid_kcs.update(targets)
            lengths.append(len(qs));target_counts.append(len(targets))
            prefix_counts.append(len({str(k) for labels in spec["history_concepts"] for k in labels}))
            unknown+=sum(q not in eligible for q in qs);total_history+=len(qs)
            task={"task_id":split+":"+uid+":"+str(row["source_row"]),"student_id":uid,"split":split,"source_row":row["source_row"],"source_split":row["source_split"],"window_length":len(row["questions"]),"padding":row["padding"],"distinct_kcs":len(full_kcs),"history_end":len(qs),
                  "target_start":len(row["questions"])*8//10,"targets":targets,
                  "raw_targets":spec["raw_targets"],"excluded_targets":spec["excluded_targets"],
                  "history_sha256":hashlib.sha256(json.dumps([qs,rs,spec["history_concepts"]],ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
                  "status":spec["status"]}
            if len(full_kcs)<MIN_DISTINCT_KC:
                task["status"]="insufficient_distinct_kcs"
            if task["status"]=="ready":
                q,r=encode_history(model,qs,rs,mapping,eligible,device)
                state=model.update(q,r);p=read_state(model,state)[0].cpu().tolist()
                mp=kc_proxy({qid:p[mapping[qid]] for qid in eligible},{k:probes[k] for k in targets})
                ev=evaluate_targets(mp,mp,targets)
                task.update(initial_target_proxy=mp,initial_mastered_count=ev["initial_score"],
                            status=ev["status"])
                initial.extend(mp.values());weak_counts.append(len(targets)-ev["initial_score"])
                if task["status"]=="eligible":
                    active_kcs.update(targets);eligible_students.add(uid);eligible_student_windows[uid]+=1
                    weak_kcs.update(k for k in targets if mp[k]<.5)
            reasons[task["status"]]+=1;tasks.append(task)
            if i%100==0:print(split,i,dict(reasons),flush=True)
    report={"students":len(seen),"windows":len(tasks),"eligible_students":len(eligible_students),"min_distinct_kcs":MIN_DISTINCT_KC,
            "window_length":stats(window_lengths),"padding_count":stats(padding_counts),"full_distinct_kcs":stats(full_counts),"prefix_distinct_kcs":stats(prefix_counts),
            "windows_per_student":stats(list(student_windows.values())),"eligible_windows_per_student":stats(list(eligible_student_windows.values())),
            "below_20_distinct_kcs":sum(n<MIN_DISTINCT_KC for n in full_counts),"eligible_unmastered_target_kcs":len(weak_kcs),
            "eligible_unmastered_count":stats([len(t["targets"])-t["initial_mastered_count"] for t in tasks if t["status"]=="eligible"]),
            "eligible_target_count":stats([len(t["targets"]) for t in tasks if t["status"]=="eligible"]),"status_counts":dict(reasons),"eligible_fraction":reasons["eligible"]/len(tasks) if tasks else None,
            "history_length":stats(lengths),"target_count":stats(target_counts),"unmastered_count":stats(weak_counts),
            "initial_target_proxy":stats(initial),"unknown_history_interactions":unknown,"history_interactions":total_history,
            "raw_target_kcs":len(raw_kcs),"supported_target_kcs":len(valid_kcs),"eligible_target_kcs":len(active_kcs),
            "eligible_target_frequency":dict(sorted(active_kcs.items())),"excluded_target_frequency":dict(sorted((raw_kcs-valid_kcs).items())),
            "eligible_target_support":stats([len(probes[k]) for t in tasks if t["status"]=="eligible" for k in t["targets"]])}
    return tasks,report,seen

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kt-root",type=Path,required=True)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--out",type=Path,default=ROOT/"artifacts/tasks/v2_qdkt_window")
    args=ap.parse_args()
    kt=args.kt_root.resolve();sys.path.insert(0,str(kt/"src"))
    import torch
    from validate_kt import load_frozen,verify_file,read_rows
    from build_diagnostic import load_frozen_protocol
    from data_pipeline import read_json,digest
    from probe_selection import load_difficulty
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    data=kt/"artifacts/data";checkpoint=kt/"artifacts/checkpoints/qdkt/best.pt"
    device=torch.device(args.device)
    model,ck,mapping,support,manifest=load_frozen(data,checkpoint,device)
    if ck.get("architecture","qdkt")!="qdkt" or ck["epoch"]!=5:raise ValueError("Expected frozen qDKT epoch5")
    probes,actions,dh=load_frozen_protocol(kt.parent,data)
    if len(probes)!=865 or sum(bool(x) for x in probes.values())!=861 or len(support["eligible_question_ids"])!=7545:
        raise ValueError("unexpected vocabulary")
    catalog=kt.parent/"processed/data/questions/question_kc.json"
    _,dhash,dmhash=load_difficulty(catalog.parent/"difficulty/train",data,manifest,catalog,support)
    splits=read_json(data/"splits.json")["students"]
    sets={k:set(map(str,v)) for k,v in splits.items()}
    for k,a in sets.items():
        for j,b in sets.items():
            if k!=j and a&b:raise ValueError("split overlap")
    identity={"protocol":"xes-lpr-v2-qdkt-window","min_distinct_kcs":MIN_DISTINCT_KC,"audit_source_sha256":digest(Path(__file__)),"checkpoint_sha256":digest(checkpoint),"checkpoint_epoch":ck["epoch"],
              "data_manifest_sha256":digest(data/"manifest.json"),"diagnostic_manifest_sha256":dh,
              "difficulty_sha256":dhash,"difficulty_manifest_sha256":dmhash,
              "device":str(device),"torch_version":str(torch.__version__),"tf32":False,
              "kt_source_sha256":{p.name:digest(p) for p in sorted((kt/"src").glob("*.py"))}}
    expected="9faf2e572fd2839f221cc5d51e68aa535ea704795eb602951133dfec8649e692"
    if identity["checkpoint_sha256"]!=expected:raise ValueError("qDKT checkpoint differs from A experiment")
    write_once(args.out/"resource_lock.json",identity)
    for split in ("lpr_train","lpr_valid"):
        name=split+"_windows.jsonl";verify_file(data,manifest,name)
        tasks,report,seen=audit(window_rows(read_rows(data/name)),model,mapping,support,probes,actions,device,split)
        if seen!=sets[split]:raise ValueError("window membership differs from frozen split")
        write_once(args.out/(split+"_tasks.json"),tasks)
        report.update(windows_sha256=digest(data/name),resource_lock_sha256=digest(args.out/"resource_lock.json"),
                      task_sha256=digest(args.out/(split+"_tasks.json")))
        write_once(args.out/(split+"_audit.json"),report)
        print(split,{k:v for k,v in report.items() if not k.endswith("frequency")},flush=True)
    print("Official test windows and histories not opened. Task audits saved to",args.out,flush=True)

if __name__=="__main__":main()

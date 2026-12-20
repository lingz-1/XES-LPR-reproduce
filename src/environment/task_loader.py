"""Load only frozen eligible window tasks; expose initial prefix, never future events."""
import hashlib
import json
from pathlib import Path
from dataclasses import dataclass

@dataclass(frozen=True)
class Task:
    task_id:str
    student_id:str
    questions:tuple
    responses:tuple
    targets:tuple
    initial_target_proxy:tuple
    initial_mastered_count:int
    concepts:tuple=()

def load_tasks(kt_root,task_dir,split):
    if split not in ("lpr_train","lpr_valid"):
        raise ValueError("test remains sealed")
    from data_pipeline import read_json,read_json as read,digest,parse_row
    from validate_kt import verify_file,read_rows
    from lpr_protocol import episode_spec
    kt=Path(kt_root).resolve();folder=Path(task_dir);data=kt/"artifacts/data"
    manifest=read(data/"manifest.json")
    name=split+"_windows.jsonl";verify_file(data,manifest,name)
    audit=read(folder/(split+"_audit.json"));task_path=folder/(split+"_tasks.json")
    if audit["resource_lock_sha256"]!=digest(folder/"resource_lock.json") or audit["task_sha256"]!=digest(task_path) or audit["windows_sha256"]!=digest(data/name):
        raise ValueError("task provenance mismatch")
    records=read(task_path)
    indexed={t["source_row"]:t for t in records}
    if len(indexed)!=len(records):raise ValueError("duplicate task window")
    result=[];seen=set()
    for raw in read_rows(data/name):
        source=int(raw["source_row"]);t=indexed[source]
        if source in seen:raise ValueError("duplicate source")
        seen.add(source)
        if t["status"]!="eligible":continue
        uid,events,padding=parse_row(raw,raw["source_split"],source)
        n=len(events);prefix=events[:n*6//10]
        qs=[e["question_id"] for e in prefix];rs=[e["correct"] for e in prefix];ks=[e["kc_ids"] for e in prefix]
        h=hashlib.sha256(json.dumps([qs,rs,ks],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        raw_targets={k for e in events[n*8//10:] for k in e["kc_ids"]}
        if (uid!=t["student_id"] or t["history_sha256"]!=h or t["source_split"]!=raw["source_split"]
            or t["history_end"]!=len(prefix) or t["window_length"]!=n or t["padding"]!=padding
            or t["target_start"]!=n*8//10 or len({k for e in events for k in e["kc_ids"]})<20
            or set(t["raw_targets"])!=raw_targets or set(t["targets"])!=raw_targets-set(t["excluded_targets"])):
            raise ValueError("window task mismatch")
        targets=tuple(t["targets"])
        if not targets or len(set(targets))!=len(targets) or set(t["initial_target_proxy"])!=set(targets):
            raise ValueError("invalid targets")
        result.append(Task(t["task_id"],uid,tuple(qs),tuple(rs),targets,
                           tuple((k,t["initial_target_proxy"][k]) for k in targets),t["initial_mastered_count"],tuple(tuple(k) for k in ks)))
    if seen!=set(indexed) or len(result)!=audit["status_counts"]["eligible"] or len({t.task_id for t in result})!=len(result):
        raise ValueError("task count mismatch")
    return tuple(result)

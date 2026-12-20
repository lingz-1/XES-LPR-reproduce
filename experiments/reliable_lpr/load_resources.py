"""Load frozen qDKT and verify the derived resource protocol before use."""
import argparse
import json
import sys
from pathlib import Path
import torch
from experiments.reliable_lpr.protocol import partition
from experiments.reliable_lpr.simulator import Simulator

ROOT = Path(__file__).resolve().parents[2]

def load(kt, task_dir, protocol_path, device):
    kt = Path(kt).resolve()
    sys.path.insert(0,str(kt/"src"))
    from build_diagnostic import verify_source
    from probe_selection import load_difficulty
    from data_pipeline import read_json, digest
    from validate_kt import load_frozen
    from src.environment.task_loader import load_tasks
    data = kt/"artifacts/data"
    catalog,kcs,support,mapping,hashes = verify_source(kt.parent,data)
    cp = kt.parent/"processed/data/questions/question_kc.json"
    difficulty,dh,dmh = load_difficulty(cp.parent/"difficulty/train",data,read_json(data/"manifest.json"),cp,support)
    protocol = read_json(protocol_path)
    if protocol["schema"] != "reliable-lpr-resource-v1" or protocol["source_hashes"] != dict(hashes,difficulty=dh,difficulty_manifest=dmh):
        raise ValueError("resource provenance mismatch")
    expected = partition(catalog,support["question_counts"],difficulty)
    for key in ("practice","probes","practice_by_kc"):
        if protocol[key] != expected[key]:
            raise ValueError("resource partition mismatch: "+key)
    checkpoint = kt/"artifacts/checkpoints/qdkt/best.pt"
    lock = read_json(Path(task_dir)/"resource_lock.json")
    if digest(checkpoint)!=lock["checkpoint_sha256"] or digest(data/"manifest.json")!=lock["data_manifest_sha256"]:
        raise ValueError("task checkpoint/data mismatch")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model,ck,mp,sp,manifest = load_frozen(data,checkpoint,torch.device(device))
    if ck.get("architecture","qdkt")!="qdkt" or mp!=mapping or sp!=support:
        raise ValueError("unexpected model or vocabulary")
    sim = Simulator(model,mapping,protocol,device)
    tasks = {split:load_tasks(kt,task_dir,"lpr_"+split) for split in ("train","valid")}
    return sim,tasks,mapping,set(support["eligible_question_ids"]),digest(protocol_path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kt-root",type=Path,default=ROOT.parent/"kt-experiment")
    p.add_argument("--task-dir",type=Path,default=ROOT/"artifacts/tasks/v2_qdkt_window")
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("output already exists")
    sim,tasks,mapping,eligible,sha=load(a.kt_root,a.task_dir,a.protocol,a.device)
    report={"protocol_sha256":sha,"splits":{}}
    for split,ts in tasks.items():
        covered=sum(sum(k in sim.ki for k in t.targets) for t in ts)
        target_audit=[{"task_id":t.task_id,"original_targets":list(t.targets),"diagnosable_targets":[k for k in t.targets if k in sim.ki],"excluded_targets":[k for k in t.targets if k not in sim.ki]} for t in ts]
        full=sum(not x["excluded_targets"] for x in target_audit)
        partial=sum(bool(x["diagnosable_targets"]) for x in target_audit)
        total=sum(len(t.targets) for t in ts)
        rows,excluded=sim.prepare(ts,mapping,eligible)
        report["splits"][split]={"original_eligible_tasks":len(ts),"retained":len(rows),
            "excluded":excluded,"full_target_tasks":full,"nonempty_intersection_tasks":partial,
            "target_audit":target_audit,"target_links":total,"covered_target_links":covered,
            "task_coverage":len(rows)/len(ts) if ts else None,
            "target_coverage":covered/total if total else None}
        print(split,{k:v for k,v in report["splits"][split].items() if k!="target_audit"},flush=True)
        del rows
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)

if __name__=="__main__":main()

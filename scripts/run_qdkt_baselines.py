"""P4 validation-only paired Random vs full Greedy KT, resumable per task."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.qdkt_adapter import load_adapter
from src.environment.task_loader import load_tasks
from src.environment.lpr_env import LPREnv,GreedyDiagnostic
from src.policies.random_policy import RandomPolicy
from src.policies.greedy_policy import GreedyPolicy
from src.evaluation.aggregate import summarize,paired_difference,unpracticed_comparison,cluster_summary,mean

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)
def read(path):return json.loads(path.read_text(encoding="utf-8"))

def run_episode(env,task,policy_name,budget,seed,chunk,kt):
    obs=env.reset(task.task_id,budget,seed)
    questions=env.get_action_space()
    policy=RandomPolicy(questions,seed,task.task_id) if policy_name=="random" else GreedyPolicy(questions,GreedyDiagnostic(env),chunk)
    def probs():
        p=env._p[0].cpu().tolist()
        return {q:p[kt.mapping[q]] for q in questions}
    initial=probs();extra=[]
    start=time.perf_counter()
    for i in range(budget):
        q=policy.select(obs)
        obs,reward,terminated,truncated,info=env.step(q)
        if terminated or truncated!=(i==budget-1):raise ValueError("budget mismatch")
        if policy_name=="greedy" and abs(reward-policy.last_gain)>1e-5:raise ValueError("oracle mismatch")
        extra.append({"candidate_count":len(questions),"fallback":False})
    row=env.evaluate()
    for trace,e in zip(row["trace"],extra):trace.update(e)
    row.update(_initial_p=initial,_final_p=probs(),elapsed_seconds=time.perf_counter()-start)
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kt-root",type=Path,required=True)
    ap.add_argument("--task-dir",type=Path,default=ROOT/"artifacts/tasks/v2_qdkt_window")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--budget",type=int,choices=(10,20),required=True)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--chunk-size",type=int,default=256)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--out",type=Path,default=ROOT/"artifacts/baselines/v2_qdkt_window")
    args=ap.parse_args()
    if args.chunk_size<1:raise ValueError("invalid chunk size")
    kt,lock=load_adapter(args.kt_root,args.task_dir,args.device)
    tasks=load_tasks(args.kt_root,args.task_dir,"lpr_valid")
    expected=read(args.task_dir/"lpr_valid_audit.json")["status_counts"]["eligible"]
    if len(tasks)!=expected or not tasks:raise ValueError("unexpected validation size")
    if args.smoke:tasks=tasks[:3]
    folder=args.out/("smoke" if args.smoke else "full")/f"budget{args.budget}_seed{args.seed}"
    identity={"protocol":"p4-paired-v2-qdkt","split":"lpr_valid","budget":args.budget,"seed":args.seed,
        "chunk_size":args.chunk_size,"smoke":args.smoke,"device":str(kt.device),"feedback":"threshold",
        "resource_lock_sha256":sha(args.task_dir/"resource_lock.json"),
        "task_sha256":sha(args.task_dir/"lpr_valid_tasks.json"),
        "task_ids":[t.task_id for t in tasks],
        "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in sorted(list((ROOT/"src").rglob("*.py"))+[Path(__file__),ROOT/"scripts/qdkt_adapter.py"])}}
    mp=folder/"manifest.json"
    if mp.exists() and read(mp)!=identity:raise ValueError("run identity changed; use a new --out")
    if not mp.exists():write(mp,identity)
    env=LPREnv(kt,tasks);rr=[];gg=[];uu=[]
    for i,t in enumerate(tasks,1):
        name=hashlib.sha256(t.task_id.encode()).hexdigest()
        path=folder/"cases"/(name+".json")
        try:
            if path.exists():
                case=read(path)
                if case["task_id"]!=t.task_id:raise ValueError("cached task mismatch")
            else:
                a=run_episode(env,t,"random",args.budget,args.seed,args.chunk_size,kt)
                b=run_episode(env,t,"greedy",args.budget,args.seed,args.chunk_size,kt)
                u=unpracticed_comparison(a,b,kt.probes)
                for row in (a,b):
                    del row["_initial_p"];del row["_final_p"]
                case={"task_id":t.task_id,"random":a,"greedy":b,"unpracticed":u}
                write(path,case)
            rr.append(case["random"]);gg.append(case["greedy"]);uu.append(case["unpracticed"])
        except Exception as exc:
            write(folder/"failure.json",{"task_id":t.task_id,"completed":i-1,"error":repr(exc)})
            raise
        if i%10==0 or i==1 or i==len(tasks):
            print(f"{i}/{len(tasks)} random Ep={mean([r['ep'] for r in rr]):.4f} greedy Ep={mean([r['ep'] for r in gg]):.4f}",flush=True)
    report={"identity":identity,"complete":True,"random":summarize(rr,kt.difficulty),
            "greedy_diagnostic":summarize(gg,kt.difficulty),"paired_greedy_minus_random":paired_difference(rr,gg),
            "unpracticed":{"random":cluster_summary(uu,"random_gain"),"greedy":cluster_summary(uu,"greedy_gain"),
                          "delta":cluster_summary(uu,"delta"),"supported_windows":sum(r["eligible_targets"]>0 for r in uu),
                          "remaining_target_links":sum(r["remaining_links"] for r in uu),
                          "eligible_targets":sum(r["eligible_targets"] for r in uu),"total_targets":sum(r["total_targets"] for r in uu)},
            "elapsed_seconds":{"random":sum(r["elapsed_seconds"] for r in rr),"greedy":sum(r["elapsed_seconds"] for r in gg)}}
    write(folder/"report.json",report)
    (folder/"failure.json").unlink(missing_ok=True)
    print("P4 complete:",folder/"report.json",flush=True)

if __name__=="__main__":main()

"""Independent G2-G6 diagnostics. Do not edit P4 src or its cached artifacts."""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.environment.kt_adapter import KTAdapter,load_adapter
from src.environment.task_loader import load_tasks
from src.evaluation.metrics import evaluate
from src.evaluation.aggregate import summarize,cluster_summary,mean
from scripts.run_baselines import read,write,sha
import torch

MODES=("G2","G3","G4","G5","G6")
QDKT_SHA="9faf2e572fd2839f221cc5d51e68aa535ea704795eb602951133dfec8649e692"

def related_questions(kt,targets):
    return {q for k in targets for q in kt.actions[k]}

def candidates_for(mode,questions,related,used):
    if mode=="G2":return tuple(q for q in questions if q not in used)
    if mode=="G3":return tuple(q for q in questions if q in related)
    if mode=="G4":return tuple(q for q in questions if q not in related)
    if mode=="G5":return tuple(questions)
    raise ValueError("unknown search mode")

def seeded_uniforms(seed,task_id,budget):
    key=int.from_bytes(hashlib.sha256(f"{seed}:{task_id}".encode()).digest()[:8],"big")
    rng=random.Random(key)
    return [rng.random() for _ in range(budget)]

@torch.inference_mode()
def expected_gains(kt,state,p,targets,candidates,chunk):
    """E[one-step gain] under Bernoulli; oracle cannot see realized random draw."""
    weights={}
    for k in targets:
        for q in kt.probes[k]:
            i=kt.mapping[q];weights[i]=weights.get(i,0.)+1/(len(targets)*len(kt.probes[k]))
    ix=torch.tensor(list(weights),device=kt.device,dtype=torch.long)
    w=torch.tensor(list(weights.values()),device=kt.device,dtype=torch.float64)
    before=kt.diagnose(p);initial=mean(before[k] for k in targets)
    result=[]
    for start in range(0,len(candidates),chunk):
        batch=candidates[start:start+chunk]
        ids=torch.tensor([kt.mapping[q] for q in batch],device=kt.device)
        n=len(batch);r=torch.cat((torch.zeros_like(ids),torch.ones_like(ids)))
        next_state=kt.model.update(ids.repeat(2)[:,None],r[:,None],tuple(t.repeat(1,2*n,1) for t in state))
        if kt._item_features is not None:
            post=(next_state[0][0]@kt._item_features[ix].T).sigmoid()
        else:post=kt.predict(next_state)[:,ix]
        if not torch.isfinite(post).all():raise ValueError("nonfinite expected gain")
        values=(post.double()@w).reshape(2,n)
        prob=p[0,ids].double()
        result.extend((((1-prob)*values[0]+prob*values[1])-initial).cpu().tolist())
    return result

def path_statistics(row,kt):
    target=set(row["initial_target_proxy"])
    weak={k for k in target if row["initial_target_proxy"][k]<.5}
    related=related_questions(kt,target);weak_q=related_questions(kt,weak)
    qs=[s["question"] for s in row["trace"]]
    first=row["first_success_step"]
    return {"target_related_rate":mean(q in related for q in qs),
            "weak_related_rate":mean(q in weak_q for q in qs),
            "adjacent_repeat_rate":mean(a==b for a,b in zip(qs,qs[1:])),
            "first_success_step":first,
            "success_by_step":{str(i):first is not None and first<=i for i in (1,2,3,5,10,20) if i<=len(qs)},
            "target_directly_practiced":len({k for k in target if any(q in kt.actions[k] for q in qs)}),
            "weak_directly_practiced":len({k for k in weak if any(q in kt.actions[k] for q in qs)}),
            "weak_count":len(weak)}

def behavior(rows,kt):
    paths=[path_statistics(r,kt) for r in rows]
    counts=Counter(s["question"] for r in rows for s in r["trace"])
    n=sum(counts.values())
    out={key:cluster_summary([{"student_id":r["student_id"],"v":p[key]} for r,p in zip(rows,paths)],"v")
         for key in ("target_related_rate","weak_related_rate","adjacent_repeat_rate","target_directly_practiced","weak_directly_practiced")}
    out.update(top_questions=[{"question":q,"count":c,"share":c/n,"difficulty":kt.difficulty[q]["difficulty"]} for q,c in counts.most_common(20)],
               top1_share=sum(c for _,c in counts.most_common(1))/n,
               top10_share=sum(c for _,c in counts.most_common(10))/n,
               hhi=sum((c/n)**2 for c in counts.values()),
               success_by_step={k:mean(p["success_by_step"][k] for p in paths) for k in paths[0]["success_by_step"]},
               ep_by_initial_weak={str(k):{"n":len(v),"mean":mean(r["ep"] for r in v)}
                   for k in ("1","2","3-5","6+")
                   for v in [[r for r,p in zip(rows,paths) if (str(p["weak_count"]) if p["weak_count"]<=2 else "3-5" if p["weak_count"]<=5 else "6+")==k]]})
    return out

@torch.inference_mode()
def rollout(kt,task,budget,seed,chunk,mode=None,fixed_trace=None,feedback="threshold",check_audit=True):
    start=time.perf_counter()
    state=kt.initialize(task.questions,task.responses);p=kt.predict(state)
    initial=kt.diagnose(p);current=initial
    if check_audit:
        if any(abs(initial[k]-v)>1e-5 for k,v in task.initial_target_proxy):
            raise ValueError("initial audit mismatch")
        if sum(initial[k]>=.5 for k in task.targets)!=task.initial_mastered_count:
            raise ValueError("initial mastery mismatch")
    related=related_questions(kt,task.targets);used=set();trace=[]
    first=None if not all(initial[k]>=.5 for k in task.targets) else 0
    uniforms=seeded_uniforms(seed,task.task_id,budget)
    initial_p=p[0].cpu().tolist()
    for i in range(budget):
        if fixed_trace is None:
            candidates=candidates_for(mode,kt.questions,related,used)
            if not candidates:
                return {"status":"infeasible","task_id":task.task_id,"student_id":task.student_id,
                        "step":i+1,"reason":"empty constrained candidates"}
            gains=expected_gains(kt,state,p,task.targets,candidates,chunk) if mode=="G5" else kt.counterfactual_gains(state,p,task.targets,candidates,chunk)
            if len(gains)!=len(candidates) or any(not math.isfinite(g) for g in gains):raise ValueError("invalid gains")
            j=max(range(len(gains)),key=gains.__getitem__);q=candidates[j];oracle_gain=gains[j];count=len(candidates)
        else:
            q=fixed_trace[i]["question"];oracle_gain=None;count=0
        prob=float(p[0,kt.mapping[q]])
        if feedback=="recorded":
            response=int(fixed_trace[i]["response"])
        elif feedback=="bernoulli":response=int(uniforms[i]<prob)
        else:response=int(prob>=.5)
        state=kt.advance(state,q,response);p=kt.predict(state);after=kt.diagnose(p)
        reward=mean(after[k]-current[k] for k in task.targets)
        if fixed_trace is None and mode!="G5" and abs(reward-oracle_gain)>1e-5:raise ValueError("oracle mismatch")
        ev=evaluate(initial,after,task.targets)
        if ev["success"] and first is None:first=i+1
        trace.append({"step":i+1,"question":q,"response":response,"probability":prob,"reward":reward,
                      "ep":ev["ep"],"success":ev["success"],"continuous_gain":ev["continuous_gain"],
                      "candidate_count":count,"fallback":False,"oracle_expected_gain":oracle_gain})
        used.add(q);current=after
    result=evaluate(initial,current,task.targets)
    final_p=p[0].cpu().tolist()
    result.update(status="complete",task_id=task.task_id,student_id=task.student_id,steps=budget,
        first_success_step=first,distinct_questions=len(used),repeat_rate=1-len(used)/budget,
        response_rate=mean(s["response"] for s in trace),initial_history_length=len(task.questions),
        initial_target_proxy={k:initial[k] for k in task.targets},final_target_proxy={k:current[k] for k in task.targets},
        trace=trace,elapsed_seconds=time.perf_counter()-start,
        _initial_p={q:initial_p[kt.mapping[q]] for q in kt.questions},
        _final_p={q:final_p[kt.mapping[q]] for q in kt.questions})
    return result

def unpracticed_pair(a,b,kt):
    excluded={s["question"] for r in (a,b) for s in r["trace"]}
    pools={k:[q for q in kt.probes[k] if q not in excluded] for k in a["initial_target_proxy"]}
    pools={k:qs for k,qs in pools.items() if qs}
    def gain(r):
        return mean(mean(r["_final_p"][q]-r["_initial_p"][q] for q in qs) for qs in pools.values())
    x,y=gain(a),gain(b)
    return {"task_id":a["task_id"],"student_id":a["student_id"],"g1_gain":x,"variant_gain":y,
            "delta":y-x if x is not None else None,"supported_targets":len(pools),"total_targets":len(a["initial_target_proxy"])}

def remove_arrays(r):
    r.pop("_initial_p",None);r.pop("_final_p",None)
    return r

def load_qdkt(kt_root,kt,lock):
    from validate_kt import load_frozen
    root=Path(kt_root).resolve();checkpoint=root/"artifacts/checkpoints/qdkt/best.pt"
    if sha(checkpoint)!=QDKT_SHA:raise ValueError("qDKT checkpoint differs from frozen experiment A")
    model,ck,mapping,support,manifest=load_frozen(root/"artifacts/data",checkpoint,kt.device)
    if ck.get("architecture","qdkt")!="qdkt" or ck["epoch"]!=5 or mapping!=kt.mapping or set(support["eligible_question_ids"])!=kt.eligible:
        raise ValueError("qDKT resource mismatch")
    return KTAdapter(model,mapping,support,kt.probes,kt.actions,kt.device,kt.difficulty)

def baseline_case(folder,task_id,budget):
    path=folder/"cases"/(hashlib.sha256(task_id.encode()).hexdigest()+".json")
    c=read(path)
    if c["task_id"]!=task_id:raise ValueError("baseline case ID mismatch")
    for key in ("random","greedy"):
        r=c[key]
        if r["task_id"]!=task_id or r["steps"]!=budget or len(r["trace"])!=budget:raise ValueError("baseline path mismatch")
    return c,sha(path)

def paired(rows_a,rows_b):
    if len(rows_a)!=len(rows_b) or any(a["task_id"]!=b["task_id"] or a["student_id"]!=b["student_id"] for a,b in zip(rows_a,rows_b)):
        raise ValueError("unpaired rows")
    return {k:cluster_summary([{"student_id":a["student_id"],"d":b[k]-a[k] if a[k] is not None and b[k] is not None else None}
                               for a,b in zip(rows_a,rows_b)],"d") for k in ("ep","continuous_gain","initial_unmastered_gain","newly_mastered","lost_mastered","success")}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kt-root",type=Path,required=True)
    ap.add_argument("--task-dir",type=Path,default=ROOT/"artifacts/tasks/v1_window")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--budget",type=int,choices=(10,20),default=10)
    ap.add_argument("--mode",choices=("G1",*MODES),required=True)
    ap.add_argument("--seed",type=int,default=42,help="G5 feedback seed; G1 baseline always seed42")
    ap.add_argument("--chunk-size",type=int,default=256)
    ap.add_argument("--students",type=int,default=200,help="fixed student cohort; 0=all")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--baseline-root",type=Path,default=ROOT/"artifacts/baselines/v1_window/full")
    ap.add_argument("--out",type=Path,default=ROOT/"artifacts/diagnostics/greedy_v1")
    args=ap.parse_args()
    if args.chunk_size<1 or args.students<0:raise ValueError("invalid settings")
    kt,lock=load_adapter(args.kt_root,args.task_dir,args.device)
    tasks=load_tasks(args.kt_root,args.task_dir,"lpr_valid")
    base=args.baseline_root/f"budget{args.budget}_seed42"
    manifest=read(base/"manifest.json");report=read(base/"report.json")
    if not report["complete"] or report["identity"]!=manifest or manifest["smoke"] or manifest["split"]!="lpr_valid" or manifest["budget"]!=args.budget or manifest["seed"]!=42 or manifest["feedback"]!="threshold":
        raise ValueError("complete full G1 baseline required")
    if manifest["resource_lock_sha256"]!=sha(args.task_dir/"resource_lock.json") or manifest["task_sha256"]!=sha(args.task_dir/"lpr_valid_tasks.json") or manifest["task_ids"]!=[t.task_id for t in tasks]:
        raise ValueError("baseline provenance mismatch")
    # Check original sources only; new diagnostic scripts do not alter G1 identity.
    for path,h in manifest["source_sha256"].items():
        if sha(ROOT/path)!=h:raise ValueError("G1 source changed: "+path)
    uids=sorted({t.student_id for t in tasks});random.Random(42).shuffle(uids)
    chosen=set(uids[:3 if args.smoke else args.students or len(uids)])
    if args.mode!="G1" or args.smoke:tasks=tuple(t for t in tasks if t.student_id in chosen)
    # G1 analysis always covers the full cohort, other arms share fixed student sample.
    folder=args.out/("smoke" if args.smoke else "formal")/f"{args.mode}_b{args.budget}_s{args.seed}_n{len({t.student_id for t in tasks})}"
    base_cases={t.task_id:baseline_case(base,t.task_id,args.budget) for t in tasks}
    identity={"version":"greedy-diagnostic-v1","mode":args.mode,"budget":args.budget,"seed":args.seed,
              "cohort_seed":42,"chunk_size":args.chunk_size,"device":str(kt.device),"smoke":args.smoke,
              "baseline_manifest_sha256":sha(base/"manifest.json"),"baseline_report_sha256":sha(base/"report.json"),
              "baseline_case_sha256":{k:v[1] for k,v in base_cases.items()},"task_ids":[t.task_id for t in tasks],
              "source_sha256":sha(Path(__file__)),"qdkt_sha256":QDKT_SHA if args.mode=="G6" else None}
    mp=folder/"manifest.json"
    if mp.exists() and read(mp)!=identity:raise ValueError("diagnostic identity differs; choose new --out")
    if not mp.exists():write(mp,identity)
    qdkt=load_qdkt(args.kt_root,kt,lock) if args.mode=="G6" else None
    rows=[];refs=[];random_refs=[];extras=[];infeasible=[];cross={}
    for i,t in enumerate(tasks,1):
        original=base_cases[t.task_id][0];g1=original["greedy"];rand=original["random"]
        if g1["student_id"]!=t.student_id or set(g1["initial_target_proxy"])!=set(t.targets):raise ValueError("baseline task mismatch")
        path=folder/"cases"/(hashlib.sha256(t.task_id.encode()).hexdigest()+".json")
        try:
            if path.exists():case=read(path)
            elif args.mode=="G1":case={"task_id":t.task_id,"result":g1}
            elif args.mode=="G6":
                arms={}
                for label,ref in (("greedy",g1),("random",rand)):
                    for feedback in ("recorded","threshold"):
                        rr=rollout(qdkt,t,args.budget,args.seed,args.chunk_size,fixed_trace=ref["trace"],feedback=feedback,check_audit=False)
                        rr["feedback_disagreement"]=mean(s["response"]!=v["response"] for s,v in zip(rr["trace"],ref["trace"]))
                        arms[label+"_"+feedback]=remove_arrays(rr)
                case={"task_id":t.task_id,"arms":arms}
            else:
                v=rollout(kt,t,args.budget,args.seed,args.chunk_size,mode=args.mode,feedback="bernoulli" if args.mode=="G5" else "threshold")
                if v["status"]=="complete":
                    # G1 replay only, no full search; verifies stored path/state.
                    a=rollout(kt,t,args.budget,42,args.chunk_size,fixed_trace=g1["trace"],feedback="recorded")
                    if any(abs(a["final_target_proxy"][k]-g1["final_target_proxy"][k])>1e-5 for k in t.targets):
                        raise ValueError("G1 replay differs")
                    u=unpracticed_pair(a,v,kt)
                    case={"task_id":t.task_id,"result":remove_arrays(v),"unpracticed":u}
                else:case={"task_id":t.task_id,"result":v}
            if case["task_id"]!=t.task_id:raise ValueError("cache task mismatch")
            if not path.exists():write(path,case)
            if args.mode=="G6":
                for key,r in case["arms"].items():cross.setdefault(key,[]).append(r)
                refs.append(g1);random_refs.append(rand)
            elif case["result"].get("status","complete")=="complete":
                rows.append(case["result"]);refs.append(g1);random_refs.append(rand)
                if "unpracticed" in case:extras.append(case["unpracticed"])
            else:infeasible.append(case["result"])
        except Exception as exc:
            write(folder/"failure.json",{"task_id":t.task_id,"completed":i-1,"error":repr(exc)});raise
        if i==1 or i%10==0 or i==len(tasks):print(args.mode,f"{i}/{len(tasks)}",flush=True)
    out={"identity":identity,"complete":True,"requested_windows":len(tasks),"infeasible_count":len(infeasible),"infeasible":infeasible}
    if args.mode=="G6":
        out["dimkt_reference"]={"greedy":summarize(refs,kt.difficulty),"random":summarize(random_refs,kt.difficulty)}
        out["qdkt"]={key:{**summarize(v,kt.difficulty),"feedback_disagreement":cluster_summary(v,"feedback_disagreement"),
                             "initial_all_mastered":sum(r["ep"] is None for r in v)} for key,v in cross.items()}
        out["qdkt_greedy_minus_random"]={f:paired(cross["random_"+f],cross["greedy_"+f]) for f in ("recorded","threshold")}
        out["cross_model_delta"]={key:paired(refs if key.startswith("greedy") else random_refs,v) for key,v in cross.items()}
    elif rows:
        out.update(variant=summarize(rows,kt.difficulty),g1_same_cohort=summarize(refs,kt.difficulty),
                   random_same_cohort=summarize(random_refs,kt.difficulty),behavior=behavior(rows,kt),
                   g1_behavior=behavior(refs,kt),random_behavior=behavior(random_refs,kt),
                   variant_minus_g1=paired(refs,rows))
        if extras:out["unpracticed"]={**{k:cluster_summary(extras,k) for k in ("g1_gain","variant_gain","delta")},
            "supported_windows":sum(r["supported_targets"]>0 for r in extras),
            "supported_targets":sum(r["supported_targets"] for r in extras),"total_targets":sum(r["total_targets"] for r in extras)}
    write(folder/"report.json",out);(folder/"failure.json").unlink(missing_ok=True)
    print("Diagnostic complete:",folder/"report.json",flush=True)

if __name__=="__main__":main()

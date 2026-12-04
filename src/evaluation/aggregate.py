"""Window macro metrics and student-cluster bootstrap."""
from collections import defaultdict,Counter
import math
import numpy as np

def mean(values):
    v=[float(x) for x in values if x is not None]
    return sum(v)/len(v) if v else None

def cluster_summary(rows,key,seed=42,draws=1000):
    groups=defaultdict(list)
    for r in rows:
        if r[key] is not None:groups[r["student_id"]].append(float(r[key]))
    if not groups:return {"mean":None,"ci95":None,"windows":0,"students":0,"student_macro":None}
    sums=np.array([sum(groups[k]) for k in sorted(groups)],dtype=float)
    counts=np.array([len(groups[k]) for k in sorted(groups)],dtype=float)
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(draws):
        i=rng.integers(0,len(sums),size=len(sums))
        samples.append(float(sums[i].sum()/counts[i].sum()))
    return {"mean":float(sums.sum()/counts.sum()),"ci95":np.quantile(samples,[.025,.975]).tolist(),
            "windows":int(counts.sum()),"students":len(groups),"student_macro":float((sums/counts).mean())}

def summarize(rows,difficulty):
    if not rows or len({r["task_id"] for r in rows})!=len(rows):
        raise ValueError("empty or duplicate results")
    keys=("ep","continuous_gain","initial_unmastered_gain","newly_mastered","lost_mastered",
          "target_mastery_rate","success","repeat_rate","response_rate","initial_score","target_count")
    report={k:cluster_summary(rows,k) for k in keys}
    first=[r["first_success_step"] for r in rows if r["first_success_step"] is not None]
    actions=[s["question"] for r in rows for s in r["trace"]]
    levels=Counter(str(difficulty[q]["difficulty_level"]) for q in actions)
    report.update(windows=len(rows),students=len({r["student_id"] for r in rows}),
        first_success_step_mean=mean(first),ever_success_count=len(first),never_success_count=len(rows)-len(first),
        target_kcs=len({k for r in rows for k in r["initial_target_proxy"]}),
        weak_target_kcs=len({k for r in rows for k,p in r["initial_target_proxy"].items() if p<.5}),
        recommended_unique_questions=len(set(actions)),total_actions=len(actions),
        difficulty_levels=dict(sorted(levels.items())),mean_difficulty=mean([difficulty[q]["difficulty"] for q in actions]),
        mean_initial_target_proxy=mean([mean(r["initial_target_proxy"].values()) for r in rows]),
        mean_candidate_count=mean([s["candidate_count"] for r in rows for s in r["trace"]]),
        fallback_count=sum(s["fallback"] for r in rows for s in r["trace"]))
    return report

def paired_difference(random_rows,greedy_rows):
    a={r["task_id"]:r for r in random_rows};b={r["task_id"]:r for r in greedy_rows}
    if len(a)!=len(random_rows) or len(b)!=len(greedy_rows) or set(a)!=set(b):raise ValueError("unpaired task sets")
    for k in a:
        if a[k]["student_id"]!=b[k]["student_id"] or a[k]["steps"]!=b[k]["steps"] or a[k]["initial_target_proxy"]!=b[k]["initial_target_proxy"]:
            raise ValueError("paired task mismatch")
    return {key:cluster_summary([{"student_id":a[k]["student_id"],"delta":b[k][key]-a[k][key]
                                  if a[k][key] is not None and b[k][key] is not None else None}
                                 for k in sorted(a)],"delta")
            for key in ("ep","continuous_gain","initial_unmastered_gain","newly_mastered","lost_mastered","success","repeat_rate")}

def unpracticed_comparison(a,b,probes):
    """Exclude the union of both paths from each target's diagnostic pool.
    Input rows carry initial/final probabilities of all supported questions
    temporarily; do not persist the large arrays in case reports.
    Use only targets with remaining support and the same subset for both arms.
    """
    if a["task_id"]!=b["task_id"]:raise ValueError("unpaired diagnostic")
    excluded={x["question"] for r in (a,b) for x in r["trace"]}
    pool={k:tuple(q for q in probes[k] if q not in excluded) for k in a["initial_target_proxy"]}
    pool={k:qs for k,qs in pool.items() if qs}
    def gain(r):
        return mean([mean([r["_final_p"][q]-r["_initial_p"][q] for q in qs]) for qs in pool.values()])
    ga,gb=gain(a),gain(b)
    return {"task_id":a["task_id"],"student_id":a["student_id"],"eligible_targets":len(pool),
            "total_targets":len(a["initial_target_proxy"]),"remaining_links":sum(map(len,pool.values())),
            "random_gain":ga,"greedy_gain":gb,"delta":gb-ga if ga is not None else None}

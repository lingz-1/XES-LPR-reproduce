"""Read-only metrics, no rounding or clipping of negative Ep."""
import math

def evaluate(initial,final,targets):
    if not targets or len(set(targets))!=len(targets):raise ValueError("invalid targets")
    a=[initial[k] for k in targets];b=[final[k] for k in targets]
    if any(p is None or not math.isfinite(p) or not 0<=p<=1 for p in a+b):
        raise ValueError("invalid target probabilities")
    e0=sum(p>=.5 for p in a);el=sum(p>=.5 for p in b);n=len(a)
    new=sum(x<.5<=y for x,y in zip(a,b))
    lost=sum(y<.5<=x for x,y in zip(a,b))
    weak=[y-x for x,y in zip(a,b) if x<.5]
    return {"ep":(el-e0)/(n-e0) if n>e0 else None,"initial_score":e0,"final_score":el,
            "target_count":n,"continuous_gain":sum(y-x for x,y in zip(a,b))/n,
            "initial_unmastered_gain":sum(weak)/len(weak) if weak else None,
            "newly_mastered":new,"lost_mastered":lost,"target_mastery_rate":el/n,"success":el==n}

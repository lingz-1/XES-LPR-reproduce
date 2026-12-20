"""Historical predictive constraint, evaluated on fixed observed sequences.
Caller must supply a calibration cohort disjoint from final evaluation.
"""
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

class HistoricalConstraint:
    def __init__(self, base, batches, delta=.002, min_group=100, group_delta=.005):
        if min(delta,group_delta)<0 or min_group<1:
            raise ValueError("invalid tolerances")
        self.batches=tuple(batches)
        self.delta=delta
        self.group_delta=group_delta
        self.min_group=min_group
        self.baseline=self.measure(base)
    @torch.no_grad()
    def measure(self,model):
        model.eval()
        sums={};counts={}
        for q,r,valid,groups in self.batches:
            if q.shape!=r.shape or valid.shape!=q[:,1:].shape or groups.shape!=valid.shape:
                raise ValueError("invalid calibration batch")
            if q.shape[1]<2:continue
            h,_=model.encode(q[:,:-1],r[:,:-1])
            logits=model.score(h,q[:,1:])
            losses=binary_cross_entropy_with_logits(logits[valid],r[:,1:][valid].float(),reduction="none")
            if not torch.isfinite(losses).all():raise ValueError("nonfinite historical loss")
            g=groups[valid]
            sums["all"]=sums.get("all",0.)+float(losses.double().sum())
            counts["all"]=counts.get("all",0)+losses.numel()
            for k in g.unique().tolist():
                mask=g==k
                key=str(k)
                sums[key]=sums.get(key,0.)+float(losses[mask].double().sum())
                counts[key]=counts.get(key,0)+int(mask.sum())
        if not counts.get("all"):raise ValueError("empty calibration cohort")
        return {k:{"n":n,"nll":sums[k]/n} for k,n in counts.items() if n}
    def check(self,model):
        observed=self.measure(model)
        if observed.keys()!=self.baseline.keys():raise ValueError("calibration groups changed")
        differences={}
        violations=[]
        for k,base in self.baseline.items():
            if observed[k]["n"]!=base["n"]:raise ValueError("calibration counts changed")
            d=observed[k]["nll"]-base["nll"]
            differences[k]=d
            if k=="all" and d>self.delta:violations.append(k)
            elif k!="all" and base["n"]>=self.min_group and d>self.group_delta:violations.append(k)
        return {"accepted":not violations,"violations":violations,"nll_delta":differences,"metrics":observed}

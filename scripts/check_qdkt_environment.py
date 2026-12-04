"""Real-resource acceptance checks on train/valid only; no policy evaluation."""
import argparse
import sys
from pathlib import Path
import math
import json
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.qdkt_adapter import load_adapter
from src.environment.task_loader import load_tasks
from src.environment.lpr_env import LPREnv,GreedyDiagnostic

def require(condition,message):
    if not condition:raise AssertionError(message)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kt-root",type=Path,required=True)
    ap.add_argument("--task-dir",type=Path,default=ROOT/"artifacts/tasks/v2_qdkt_window")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--cases",type=int,default=8)
    args=ap.parse_args()
    if args.cases<1:raise ValueError("cases must be positive")
    kt,lock=load_adapter(args.kt_root,args.task_dir,args.device)
    for split in ("lpr_train","lpr_valid"):
        tasks=load_tasks(args.kt_root,args.task_dir,split)
        print(split,"tasks",len(tasks),flush=True)
        expected=json.loads((args.task_dir/(split+"_audit.json")).read_text(encoding="utf-8"))["status_counts"]["eligible"]
        require(len(tasks)==expected and expected>0,"unexpected frozen task count")
        env=LPREnv(kt,tasks)
        for t in tasks[:args.cases]:
            obs=env.reset(t.task_id,10)
            require(len(obs["kc_state"])==865 and sum(obs["kc_mask"].values())==861,"KC coverage")
            require(len(env.get_action_space())==7545,"action coverage")
            initial=env.evaluate()
            require(initial["ep"]==0 and initial["steps"]==0,"initial metrics")
            state=kt.initialize(t.questions,t.responses)
            p=kt.predict(state)
            with torch.inference_mode():
                torch.testing.assert_close(p,kt.model.predict_all(state),atol=1e-6,rtol=1e-6)
            candidates=kt.questions[:8]
            gains=GreedyDiagnostic(env).gains(candidates,chunk_size=3)
            require(env.evaluate()==initial,"counterfactual changed state")
            for q,gain in zip(candidates,gains):
                env.reset(t.task_id,10)
                _,reward,_,_,_=env.step(q)
                require(abs(reward-gain)<1e-5,"batched vs sequential gain")
            env.reset(t.task_id,10)
            try:env.step("INVALID")
            except ValueError:pass
            else:raise AssertionError("illegal action accepted")
            require(env.evaluate()==initial,"illegal action changed state")
            rewards=[]
            for i in range(10):
                q=candidates[i%len(candidates)]
                obs,reward,terminated,truncated,info=env.step(q)
                require(not terminated and truncated==(i==9),"budget contract")
                rewards.append(reward)
                full=kt.initialize(obs["history_questions"],obs["history_responses"])
                torch.testing.assert_close(env._p,kt.predict(full),atol=1e-5,rtol=1e-5)
            final=env.evaluate()
            require(abs(sum(rewards)-final["continuous_gain"])<1e-10,"reward telescoping")
            require(final["final_score"]-final["initial_score"]==final["newly_mastered"]-final["lost_mastered"],"mastery accounting")
            try:env.step(candidates[0])
            except RuntimeError:pass
            else:raise AssertionError("budget exceeded")
            env.reset(t.task_id,10)
            require(env.evaluate()==initial,"reset contamination")
            print("PASS",split,t.task_id,flush=True)
        # Bernoulli stream must be repeatable across resets.
        t=tasks[0];e=LPREnv(kt,tasks,feedback="bernoulli")
        def replay():
            e.reset(t.task_id,20,42)
            for _ in range(20):e.step(kt.questions[0])
            return e.evaluate()
        require(replay()==replay(),"Bernoulli reproducibility")
    print("qDKT P3 acceptance PASS; official test untouched",flush=True)

if __name__=="__main__":main()

"""Fixed-budget question-level environment. No future history exposed."""
import hashlib
import random
from src.evaluation.metrics import evaluate

class LPREnv:
    def __init__(self,adapter,tasks,feedback="threshold"):
        if feedback not in ("threshold","bernoulli"):raise ValueError("unknown feedback")
        self._kt=adapter;self._tasks={t.task_id:t for t in tasks};self.feedback=feedback
        if len(self._tasks)!=len(tasks):raise ValueError("duplicate task")
        self._task=None

    def get_action_space(self):
        return self._kt.questions

    def reset(self,task_id,budget=10,feedback_seed=42):
        if budget not in (10,20):raise ValueError("unsupported budget")
        t=self._tasks[task_id]
        self._task=None
        state=self._kt.initialize(t.questions,t.responses);p=self._kt.predict(state)
        initial=self._kt.diagnose(p)
        if any(initial[k] is None for k in t.targets):raise ValueError("unsupported target")
        old=dict(t.initial_target_proxy)
        if any(abs(initial[k]-old[k])>1e-5 for k in t.targets):raise ValueError("initial proxy differs from task audit")
        e0=sum(initial[k]>=.5 for k in t.targets)
        if e0!=t.initial_mastered_count or e0==len(t.targets):raise ValueError("initial mastery differs from task audit")
        self._task=t;self._state=state;self._p=p;self._initial=initial;self._current=dict(initial)
        self._budget=budget;self._trace=[];self._first_success=None
        seed=int.from_bytes(hashlib.sha256(f"{feedback_seed}:{task_id}".encode()).digest()[:8],"big")
        rng=random.Random(seed);self._uniforms=tuple(rng.random() for _ in range(budget))
        return self.get_state()

    def _check(self):
        if self._task is None:raise RuntimeError("reset required")

    def get_state(self):
        self._check();t=self._task
        return {"task_id":t.task_id,"targets":t.targets,"history_questions":t.questions+tuple(x["question"] for x in self._trace),
                "history_responses":t.responses+tuple(x["response"] for x in self._trace),
                "kc_state":dict(self._current),"kc_mask":{k:v is not None for k,v in self._current.items()},
                "remaining_budget":self._budget-len(self._trace)}

    def step(self,question_id):
        self._check()
        if len(self._trace)>=self._budget:raise RuntimeError("episode budget exhausted")
        if question_id not in self._kt.eligible:raise ValueError("illegal action")
        t=self._task;prob=float(self._p[0,self._kt.mapping[question_id]])
        response=int(prob>=.5) if self.feedback=="threshold" else int(self._uniforms[len(self._trace)]<prob)
        state=self._kt.advance(self._state,question_id,response);p=self._kt.predict(state)
        current=self._kt.diagnose(p)
        reward=sum(current[k]-self._current[k] for k in t.targets)/len(t.targets)
        ev=evaluate(self._initial,current,t.targets)
        previous=evaluate(self._initial,self._current,t.targets)
        self._state=state;self._p=p;self._current=current
        step=len(self._trace)+1
        if ev["success"] and self._first_success is None:self._first_success=step
        info={"step":step,"question":question_id,"response":response,"probability":prob,"reward":reward,
              "mastery_count_reward":ev["final_score"]-previous["final_score"],"success":ev["success"],
              "ep":ev["ep"],"continuous_gain":ev["continuous_gain"]}
        self._trace.append(info)
        return self.get_state(),reward,False,step==self._budget,dict(info)

    def evaluate(self):
        self._check();out=evaluate(self._initial,self._current,self._task.targets)
        n=len(self._trace);distinct=len({x["question"] for x in self._trace})
        out.update(task_id=self._task.task_id,student_id=self._task.student_id,steps=n,
                   first_success_step=self._first_success,distinct_questions=distinct,
                   repeat_rate=1-distinct/n if n else None,
                   response_rate=sum(x["response"] for x in self._trace)/n if n else None,
                   initial_history_length=len(self._task.questions),
                   initial_target_proxy={k:self._initial[k] for k in self._task.targets},
                   final_target_proxy={k:self._current[k] for k in self._task.targets},
                   trace=[dict(x) for x in self._trace])
        return out

class GreedyDiagnostic:
    """Privileged oracle, never passed to ordinary policies."""
    def __init__(self,env):self._env=env
    def gains(self,candidates,chunk_size=256):
        e=self._env;e._check()
        if e.feedback!="threshold":raise ValueError("oracle defined for threshold feedback only")
        return e._kt.counterfactual_gains(e._state,e._p,e._task.targets,tuple(candidates),chunk_size)

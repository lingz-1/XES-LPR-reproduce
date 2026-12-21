"""Shared question-level LPR protocol. Policies never receive the simulator."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean
from types import MappingProxyType
from typing import Mapping

from src.environment.lpr_env import LPREnv
from src.evaluation.aggregate import cluster_summary
from src.policies.random_policy import RandomPolicy


@dataclass(frozen=True)
class Resources:
    questions: tuple
    by_kc: Mapping

    @classmethod
    def from_adapter(cls, kt):
        return cls(tuple(kt.questions), MappingProxyType(
            {k: tuple(sorted(set(qs))) for k, qs in kt.actions.items()}))


class Uniform(RandomPolicy):
    def __init__(self, resources, seed, task_id):
        super().__init__(resources.questions, seed, task_id)


class TargetRandom(RandomPolicy):
    """Uniform over the union of target item pools, not over KC links."""
    def __init__(self, resources, seed, task_id):
        super().__init__(resources.questions, seed, task_id)
        self.pools = resources.by_kc

    def select(self, obs):
        qs = sorted({q for k in obs["targets"] for q in self.pools[k]})
        return self.rng.choice(qs)


class Weakest(RandomPolicy):
    def __init__(self, resources, seed, task_id):
        super().__init__(resources.questions, seed, task_id)
        self.pools = resources.by_kc

    def select(self, obs):
        k = min(obs["targets"], key=lambda k: (obs["kc_state"][k], k))
        return self.rng.choice(self.pools[k])


POLICIES = {"random": Uniform, "target_random": TargetRandom, "weakest": Weakest}


def rollout(env, task_id, policy, budget, seed):
    obs = env.reset(task_id, budget=budget, feedback_seed=seed)
    for t in range(1, budget + 1):
        question = policy.select(obs)
        if not isinstance(question, str):
            raise ValueError("select must return one question ID as a string")
        obs, reward, terminated, truncated, info = env.step(question)
        if terminated or truncated != (t == budget):
            raise RuntimeError("fixed horizon violated")
        if hasattr(policy, "observe"):
            policy.observe(reward, truncated, info)
    row = env.evaluate()
    if row["steps"] != budget or row["ep"] is None:
        raise RuntimeError("incomplete or unscorable episode")
    return dict(row, seed=seed, budget=budget, feedback=env.feedback)


def episodes(kt, tasks, policies, budget, seeds, feedback):
    env = LPREnv(kt, tasks, feedback=feedback)
    resources = Resources.from_adapter(kt)
    for task in tasks:
        supported = {k for k in task.targets if kt.probes.get(k) and kt.actions.get(k)}
        if supported != set(task.targets):
            raise ValueError("target has no diagnostic or action pool")
        for seed in seeds:
            for name, factory in policies.items():
                policy = factory(resources, seed, task.task_id)
                yield dict(rollout(env, task.task_id, policy, budget, seed), policy=name)


METRICS = ("ep", "continuous_gain", "initial_unmastered_gain", "target_mastery_rate",
           "initial_score", "final_score", "target_count", "newly_mastered",
           "lost_mastered", "success", "repeat_rate", "response_rate")


def summarize(rows, tasks, names, seeds, budget, feedback):
    """Average seeds within task, then pair by window and cluster by student."""
    groups = defaultdict(dict)
    ids = {t.task_id: t.student_id for t in tasks}
    if not ids or len(ids) != len(tasks) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("invalid cohort or seeds")
    for row in rows:
        name, tid, seed = row["policy"], row["task_id"], row["seed"]
        if (name not in names or tid not in ids or ids[tid] != row["student_id"]
                or row["steps"] != budget or row["budget"] != budget
                or row["feedback"] != feedback or seed not in seeds
                or seed in groups[name, tid]):
            raise ValueError("incompatible or duplicate episode")
        groups[name, tid][seed] = row
    means = {}
    for name in names:
        means[name] = {}
        for tid, student in ids.items():
            block = groups[name, tid]
            if set(block) != set(seeds):
                raise ValueError(f"missing episode for {name} {tid}")
            means[name][tid] = dict(student_id=student, **{
                k: mean(float(block[s][k]) for s in seeds) for k in METRICS})
    scores = {name: {k: cluster_summary(list(data.values()), k) for k in METRICS}
              for name, data in means.items()}
    paired = {}
    for i, name in enumerate(names):
        for ref in names[:i]:
            diffs = [dict(student_id=ids[t], **{
                k: means[name][t][k] - means[ref][t][k] for k in METRICS}) for t in ids]
            paired[f"{name} - {ref}"] = {
                k: cluster_summary(diffs, k) for k in ("ep", "continuous_gain", "success")}
    return {"scores": scores, "paired": paired, "episodes": len(rows)}

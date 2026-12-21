"""Run from the repository root with python -m scripts.run_standard."""
import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import torch
from scripts.qdkt_adapter import load_adapter
from src.benchmark import POLICIES, episodes, summarize
from src.environment.task_loader import load_tasks

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def resolve(name):
    if name in POLICIES:
        return POLICIES[name]
    module, sep, symbol = name.partition(":")
    if not sep:
        raise ValueError("unknown policy, use module:factory")
    return getattr(importlib.import_module(module), symbol)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kt-root", type=Path, default=ROOT.parent/"kt-experiment")
    p.add_argument("--tasks", type=Path, default=ROOT/"artifacts/tasks/v2_qdkt_window")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split", choices=["lpr_train", "lpr_valid"], default="lpr_valid")
    p.add_argument("--budgets", nargs="+", type=int, choices=[10, 20], default=[10, 20])
    p.add_argument("--feedback", choices=["bernoulli", "threshold"], default="bernoulli")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--policies", nargs="+", default=list(POLICIES))
    p.add_argument("--limit", type=int, help="developer smoke only")
    a = p.parse_args()
    for values in (a.policies, a.seeds, a.budgets):
        if len(values) != len(set(values)):
            p.error("duplicate policy, seed or budget")
    if a.limit is not None and a.limit < 1:
        p.error("limit must be positive")
    policies = {name: resolve(name) for name in a.policies}
    kt, lock = load_adapter(a.kt_root, a.tasks, a.device)
    cohorts = {s: load_tasks(a.kt_root, a.tasks, s) for s in ("lpr_train", "lpr_valid")}
    train, valid = ({t.student_id for t in cohort} for cohort in cohorts.values())
    if train & valid:
        raise ValueError("student leakage")
    tasks = cohorts[a.split][:a.limit]
    if not tasks:
        raise ValueError("empty cohort")
    source = ["scripts/run_standard.py", "scripts/qdkt_adapter.py", "src/benchmark.py",
              "src/environment/lpr_env.py", "src/environment/task_loader.py",
              "src/environment/kt_adapter.py", "src/evaluation/metrics.py",
              "src/evaluation/aggregate.py", "src/policies/random_policy.py"]
    config = dict(protocol="xes-window-closed-loop-v1", split=a.split, feedback=a.feedback,
                  policies=a.policies, seeds=a.seeds, budgets=a.budgets, smoke=a.limit is not None,
                  windows=len(tasks), students=len({t.student_id for t in tasks}),
                  candidates=len(kt.questions), threshold=0.5, device=a.device,
                  torch_version=str(torch.__version__), checkpoint=lock["checkpoint_sha256"],
                  lock_sha256=sha(a.tasks/"resource_lock.json"),
                  tasks_sha256=sha(a.tasks/f"{a.split}_tasks.json"),
                  source_sha256={f: sha(ROOT/f) for f in source},
                  policy_sha256={n: sha(inspect.getfile(f)) for n, f in policies.items()})
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out/"config.json", config)
    write(a.out/"cohort.json", [t.task_id for t in tasks])
    reports = {}
    for budget in a.budgets:
        path = a.out/f"episodes_{budget}.jsonl"
        rows = []
        with path.open("x", encoding="utf-8") as stream:
            for row in episodes(kt, tasks, policies, budget, a.seeds, a.feedback):
                stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False)+"\n")
                rows.append({k: v for k, v in row.items()
                             if k not in ("trace", "initial_target_proxy", "final_target_proxy")})
                if len(rows) % 500 == 0:
                    print(budget, len(rows), "episodes", flush=True)
        report = summarize(rows, tasks, a.policies, a.seeds, budget, a.feedback)
        report["episodes_sha256"] = sha(path)
        reports[str(budget)] = report
        print(budget, {n: v["ep"]["mean"] for n, v in report["scores"].items()}, flush=True)
    write(a.out/"report.json", dict(config=config, by_budget=reports, complete=True))


if __name__ == "__main__":
    main()

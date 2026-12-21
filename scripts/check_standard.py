"""Verify completed runs and report sensitivity to the initial Ep denominator."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

from scripts.run_standard import ROOT, sha, write
from src.evaluation.metrics import evaluate


def verify_episode(row, task, budget, feedback):
    initial, final = row["initial_target_proxy"], row["final_target_proxy"]
    targets = task["targets"]
    if (set(initial) != set(targets) or set(final) != set(targets)
            or row["student_id"] != task["student_id"]
            or row["initial_history_length"] != task["history_end"]
            or row["steps"] != budget or row["budget"] != budget
            or row["feedback"] != feedback or len(row["trace"]) != budget
            or any(abs(initial[k]-task["initial_target_proxy"][k]) > 1e-5 for k in targets)):
        raise ValueError("task/rollout mismatch")
    ev = evaluate(initial, final, targets)
    if ev["ep"] is None or any(not math.isclose(row[k], v, abs_tol=1e-10)
                               for k, v in ev.items()):
        raise ValueError("invalid final score")
    key = f"{row['seed']}:{row['task_id']}".encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    gain, first, score = 0., None, ev["initial_score"]
    for i, step in enumerate(row["trace"], 1):
        prob = step["probability"]
        answer = int(prob >= .5) if feedback == "threshold" else int(rng.random() < prob)
        score += step["mastery_count_reward"]
        gain += step["reward"]
        ep = (score - ev["initial_score"]) / (len(targets) - ev["initial_score"])
        if (step["step"] != i or not 0 <= prob <= 1 or step["response"] != answer
                or not isinstance(step["question"], str) or not 0 <= score <= len(targets)
                or step["success"] != (score == len(targets)) or step["ep"] != ep
                or not math.isclose(gain, step["continuous_gain"], abs_tol=1e-10)):
            raise ValueError("invalid transition")
        if step["success"] and first is None:
            first = i
    if (first != row["first_success_step"] or score != ev["final_score"]
            or not math.isclose(gain, ev["continuous_gain"], abs_tol=1e-10)):
        raise ValueError("trace and endpoint disagree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tasks", type=Path, default=ROOT/"artifacts/tasks/v2_qdkt_window")
    args = parser.parse_args()
    run = args.run
    report = json.loads((run/"report.json").read_text(encoding="utf-8"))
    cfg = report["config"]
    task_path = args.tasks/(cfg["split"] + "_tasks.json")
    if (not report["complete"] or cfg != json.loads((run/"config.json").read_text(encoding="utf-8"))
            or cfg["tasks_sha256"] != sha(task_path)
            or cfg["lock_sha256"] != sha(args.tasks/"resource_lock.json")):
        raise ValueError("run provenance mismatch")
    eligible = {t["task_id"]: t for t in json.loads(task_path.read_text(encoding="utf-8"))
                if t["status"] == "eligible"}
    ids = json.loads((run/"cohort.json").read_text(encoding="utf-8"))
    if (len(ids) != cfg["windows"] or ids != list(eligible)[:len(ids)]
            or (not cfg["smoke"] and len(ids) != len(eligible))):
        raise ValueError("cohort mismatch")
    output = {}
    for budget in cfg["budgets"]:
        expected = {(t, p, s) for t in ids for p in cfg["policies"] for s in cfg["seeds"]}
        path = run/f"episodes_{budget}.jsonl"
        summary = report["by_budget"][str(budget)]
        if sha(path) != summary["episodes_sha256"] or summary["episodes"] != len(expected):
            raise ValueError("trace file mismatch")
        groups = defaultdict(list)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                tid, name = row["task_id"], row["policy"]
                expected.remove((tid, name, row["seed"]))
                verify_episode(row, eligible[tid], budget, cfg["feedback"])
                gap = row["target_count"] - row["initial_score"]
                for label in ["all", "1" if gap == 1 else "2-4" if gap <= 4 else "5+"]:
                    groups[name, label].append((row["ep"], row["continuous_gain"], row["success"]))
        if expected:
            raise ValueError("unpaired trajectories")
        result = {}
        for (name, label), values in groups.items():
            result.setdefault(name, {})[label] = dict(
                windows=len(values)//len(cfg["seeds"]), **{
                    k: mean(v[i] for v in values)
                    for i, k in enumerate(("ep", "continuous_gain", "success"))})
            if label == "all" and not math.isclose(result[name][label]["ep"],
                    summary["scores"][name]["ep"]["mean"], abs_tol=1e-10):
                raise ValueError("aggregate mismatch")
        output[budget] = result
        print(budget, summary["episodes"], "episodes verified")
    write(run/"verified_by_gap.json", output)


if __name__ == "__main__":
    main()

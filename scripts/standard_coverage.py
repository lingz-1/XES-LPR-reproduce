"""Reconcile interaction, student and window denominators without opening test records."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(records):
    return dict(windows=len(records), students=len({r["student_id"] for r in records}),
                interactions=sum(r["window_length"] for r in records),
                prefix=sum(r["history_end"] for r in records),
                hidden=sum(r["target_start"] - r["history_end"] for r in records),
                suffix=sum(r["window_length"] - r["target_start"] for r in records))


def check_split(data, folder, split, manifest, coverage):
    from data_pipeline import digest, parse_row
    from validate_kt import read_rows, verify_file
    name = split + "_windows.jsonl"
    verify_file(data, manifest, name)
    audit = read(folder/f"{split}_audit.json")
    path = folder/f"{split}_tasks.json"
    if (digest(path) != audit["task_sha256"] or digest(data/name) != audit["windows_sha256"]
            or digest(folder/"resource_lock.json") != audit["resource_lock_sha256"]):
        raise ValueError("audit provenance mismatch")
    records = read(path)
    index = {t["source_row"]: t for t in records}
    if len(index) != len(records):
        raise ValueError("duplicate source rows")
    for raw in read_rows(data/name):
        i = int(raw["source_row"])
        task = index.pop(i)
        uid, events, padding = parse_row(raw, raw["source_split"], i)
        n = len(events)
        goals = {k for event in events[8*n//10:] for k in event["kc_ids"]}
        distinct = {k for event in events for k in event["kc_ids"]}
        if (uid != task["student_id"] or n != task["window_length"] or padding != task["padding"]
                or task["history_end"] != 6*n//10 or task["target_start"] != 8*n//10
                or goals != set(task["raw_targets"]) or len(distinct) != task["distinct_kcs"]
                or set(task["targets"]) != goals - set(task["excluded_targets"])):
            raise ValueError(f"{split} window mismatch at {i}")
        if len(distinct) < 20:
            status = "insufficient_distinct_kcs"
        elif not task["targets"] or not task["history_end"]:
            status = "empty_history_or_targets"
        else:
            n0 = sum(v >= .5 for v in task["initial_target_proxy"].values())
            if task["initial_mastered_count"] != n0:
                raise ValueError("initial score mismatch")
            status = "initial_all_mastered" if n0 == len(task["targets"]) else "eligible"
        if status != task["status"]:
            raise ValueError("wrong eligibility")
    totals = describe(records)
    if index or any(totals[k] != coverage[split][k] for k in ("students", "interactions")):
        raise ValueError("coverage mismatch")
    if Counter(t["status"] for t in records) != audit["status_counts"]:
        raise ValueError("status counts differ")
    eligible = [t for t in records if t["status"] == "eligible"]
    gaps = Counter(len(t["targets"]) - t["initial_mastered_count"] for t in eligible)
    return dict(all_windows=totals, status={
        s: describe([t for t in records if t["status"] == s]) for s in sorted(audit["status_counts"])},
        eligible_initial_unmastered=dict(sorted(gaps.items())),
        excluded_target_links=sum(len(t["excluded_targets"]) for t in records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kt-root", type=Path, default=ROOT.parent/"kt-experiment")
    p.add_argument("--tasks", type=Path, default=ROOT/"artifacts/tasks/v2_qdkt_window")
    p.add_argument("--out", type=Path, default=ROOT/"artifacts/standard/coverage.json")
    a = p.parse_args()
    sys.path.insert(0, str(a.kt_root.resolve()/"src"))
    from data_pipeline import digest
    data = a.kt_root/"artifacts/data"
    if digest(data/"manifest.json") != read(a.tasks/"resource_lock.json")["data_manifest_sha256"]:
        raise ValueError("wrong KT manifest")
    manifest, coverage = read(data/"manifest.json"), read(data/"coverage.json")
    keys = ("students", "interactions")
    counts = {s: {k: coverage[s][k] for k in keys}
              for s in ("kt_train", "kt_valid", "lpr_train", "lpr_valid", "test")}
    result = dict(total={k: sum(v[k] for v in counts.values()) for k in keys}, splits=counts,
                  test_source="aggregate coverage.json only", lpr={
                      s: check_split(data, a.tasks, s, manifest, coverage)
                      for s in ("lpr_train", "lpr_valid")})
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["total"], a.out)


if __name__ == "__main__":
    main()

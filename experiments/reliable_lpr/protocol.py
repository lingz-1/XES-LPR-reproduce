"""Development protocol: disjoint practice and diagnostic resources.
Only KT-training support and difficulty are used. Original artifacts unchanged.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def partition(catalog, counts, difficulty):
    from probe_selection import build_pools
    # verify_source returns sets; probe_selection expects indexable sequences.
    catalog = {q: sorted(ks) for q, ks in catalog.items()}
    actions, probes = build_pools(catalog, counts, difficulty, strategy="difficulty")
    held = {q for qs in probes.values() for q in qs}
    eligible = {q for q, n in counts.items() if n > 0}
    if not eligible <= set(catalog):
        raise ValueError("unknown supported question")
    practice = eligible - held
    by_kc = {str(k): [] for ks in catalog.values() for k in ks}
    for q in sorted(practice):
        for k in set(catalog[q]):
            by_kc[str(k)].append(q)
    if not held or not practice or held & practice:
        raise ValueError("invalid partition")
    if any(not set(actions[k]) <= practice for k in probes):
        raise ValueError("practice coverage mismatch")
    return {"practice": sorted(practice), "probes": probes,
            "practice_by_kc": by_kc,
            "coverage": {"supported_items": len(eligible),
                         "practice_items": len(practice),
                         "probe_items": len(held),
                         "independently_diagnosable_kcs": len(probes),
                         "practice_kcs": sum(bool(v) for v in by_kc.values()),
                         "excluded_diagnostic_kcs": sorted(set(by_kc)-set(probes))}}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kt-root", type=Path, default=ROOT.parent/"kt-experiment")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    kt = a.kt_root.resolve()
    sys.path.insert(0, str(kt/"src"))
    from build_diagnostic import verify_source
    from probe_selection import load_difficulty
    from data_pipeline import read_json
    data = kt/"artifacts/data"
    workspace = kt.parent
    catalog, kcs, support, mapping, hashes = verify_source(workspace, data)
    cp = workspace/"processed/data/questions/question_kc.json"
    difficulty, dh, dmh = load_difficulty(cp.parent/"difficulty/train", data,
        read_json(data/"manifest.json"), cp, support)
    result = partition(catalog, support["question_counts"], difficulty)
    result["coverage"]["excluded_diagnostic_kcs"] = sorted(set(map(str,kcs))-set(result["probes"]))
    result["schema"] = "reliable-lpr-resource-v1"
    result["source_hashes"] = dict(hashes, difficulty=dh, difficulty_manifest=dmh)
    result["limitation"] = "Diagnostic items are disjoint from practice, not from KT training; no independent final evaluation pool yet."
    raw = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(raw)
    print(json.dumps(result["coverage"], ensure_ascii=False))
    print("protocol_sha256", hashlib.sha256(a.output.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()

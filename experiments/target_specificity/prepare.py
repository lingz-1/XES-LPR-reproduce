"""Stage the archived scripts in their original workspace layout without replacing local edits."""
from pathlib import Path
import argparse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DESTINATIONS = {
    "ppo20_qdkt_v2": PROJECT / "artifacts/ppo20_qdkt_v2",
    "feasibility_full": PROJECT.parent / "processed/data/graph/ability_graph_v3_semantic/feasibility_full",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="copy missing scripts and decisions")
    args = parser.parse_args()
    missing = []
    for key, destination in DESTINATIONS.items():
        directory = HERE / key
        for src in sorted(directory.rglob("*")):
            if src.suffix != ".py" and src.name != "decisions.txt":
                continue
            dst = destination / src.relative_to(directory)
            if dst.exists():
                if dst.read_text(encoding="utf-8-sig").rstrip() != src.read_text(encoding="utf-8-sig").rstrip():
                    raise SystemExit(f"Local file differs, stopping before installation: {dst}")
            else:
                missing.append((src, dst))
    for src, dst in missing:
        print(dst)
        if args.install:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("xb") as stream:
                stream.write(src.read_bytes())
    print(f"{len(missing)} files " + ("installed" if args.install else "missing"))

if __name__ == "__main__":
    main()

# P3 unified environment

Window task protocol v1.1, DIMKT epoch14, 1789 train / 865 valid eligible windows. Test remains sealed. No raw data or weights copied.

Run from repository root in KnowLP:
```powershell
python -m unittest discover -s tests -v
python -u scripts/check_environment.py --kt-root ../kt-experiment --device cuda --cases 8
```
Use existing artifacts/tasks/v1_window. The resource lock and audit hashes must match; no task regeneration by default. Loader returns only initial history and fixed targets. KT adapter caches state-independent DIMKT item embeddings. Environment uses exact Python KC means as in audit. Fixed budget 10/20; no early success termination; continuous reward and separate mastery-count reward. Evaluation additionally reports new/lost mastery and initially weak target gain. Unknown KC remains null+mask. GreedyDiagnostic is privileged and isolated; its batched target-probe evaluation is checked against sequential steps. Ordinary policy interface receives observation, not oracle or model. Python encapsulation is not a security sandbox; runner must enforce interface discipline.

Acceptance checks: both task sets load, action/KC coverage, initial audit agreement on selected tasks, cached vs original predictions, batch vs sequential oracle, full vs incremental history, invalid actions, reset, budget, reward accounting, deterministic Bernoulli seed. No GPU execution performed by repository authoring assistant; user runs checks locally. P4 runner and baseline policies not implemented yet.

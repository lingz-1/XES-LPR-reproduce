# P4 validation diagnostics

P3 real-resource acceptance PASS reported by user. Frozen window cohort: 1789 train, 865 valid. P4 evaluates all 865 valid windows only, separately at budgets 10 and 20, threshold feedback, seed42. No training. Random uniformly samples with replacement from 7545 actions, using task-specific seed. Greedy KT enumerates all 7545 actions every step, maximizes one-step continuous target gain, lexical ID tie break, even if all gains negative. Greedy is a privileged simulator diagnostic, not a fair ordinary policy or a long-horizon upper bound. No extra policies.

Run:
```powershell
python -m unittest discover -s tests -v
python -u scripts/run_baselines.py --kt-root ../kt-experiment --device cuda --budget 10 --smoke
python -u scripts/run_baselines.py --kt-root ../kt-experiment --device cuda --budget 10
python -u scripts/run_baselines.py --kt-root ../kt-experiment --device cuda --budget 20
```
Default chunk 256; change --chunk-size before a new run only, or use a new --out if identity differs. Smoke uses first 3 fixed tasks and separate output. Full runs include all validation tasks. Each completed pair is atomically cached; interruption resumes with same command. Failures are recorded and no partial report is promoted. One seed is for initial diagnostics, not final multi-seed policy comparison.

Outputs artifacts/baselines/v1_window/full/budget{10,20}_seed42/report.json and local cases/. Report includes window macro, student macro and cluster bootstrap CI, paired differences, newly/lost mastery, repetition, difficulty, response rate, coverage, runtime, and paired unpracticed probe gains excluding union of both paths; unsupported targets excluded only from that supplementary metric. Keep per-task records private. Official test remains sealed. Bernoulli robustness and qDKT cross-model execution are later stages. No real GPU execution of P4 by authoring assistant.

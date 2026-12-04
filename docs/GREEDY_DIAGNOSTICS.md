# Greedy saturation diagnostics (G1–G6)

Validation-only; no KT retraining, no task changes, no new formal baseline. Original P4 source files and artifacts are untouched so ongoing runs and resume identity stay valid. Finish the original full G1 run for a given budget before running these diagnostics. Official Test remains sealed.

| ID | Intervention | Interpretation |
|---|---|---|
| G1 | Read completed Random and unrestricted Greedy traces, no new search | First success, direct target and initially weak target association, repetition, concentration, difficulty, Ep by weak count |
| G2 | Full Greedy excluding earlier recommended questions in this episode | Repeated practice dependence (initial historical items not excluded) |
| G3 | Full Greedy restricted to union of all target-associated questions | Direct target action benefit |
| G4 | Full Greedy excluding union of all target-associated questions | Non-direct-target optimization, not proof of unrelatedness (prerequisites may exist) |
| G5 | Full Greedy maximizing expected one-step continuous gain under Bernoulli | Sensitivity to deterministic response; both possible responses evaluated, actual response sampled independently of oracle |
| G6 | Fixed DIMKT Greedy and Random paths replayed in qDKT | Recorded DIMKT response replay and qDKT-generated threshold response replay separately |

G2–G5 preserve all other settings and use the same fixed student cohort, including all eligible windows for sampled students. Default 200 of 688 students, selected by shuffling sorted IDs with seed42, no outcome-based filtering; --students 0 uses all. G1 descriptive analysis uses full 865 windows; every intervention report contains the exact matched G1 reference. Smoke uses 3 fixed students and separate artifacts. G2/G3/G4 empty candidate sets explicitly reported as infeasible, no fallback. G5 --seed 42/43/44 changes only realized feedback stream, not cohort. G6 keeps DIMKT cohort even if qDKT initial targets all mastered: Ep null on those windows, continuous gain on all; cross-model Ep difference only on common defined subset. Compare Greedy vs Random within qDKT, not just raw Ep across models. qDKT checkpoint SHA and epoch verified.

## Commands (PowerShell)
After original P4 budget10 completes:

```powershell
python -m unittest discover -s tests -v
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G1 --budget 10
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G4 --budget 10 --smoke
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G6 --budget 10 --smoke
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G4 --budget 10
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G6 --budget 10
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G2 --budget 10
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G3 --budget 10
python -u scripts/greedy_diagnostics.py --kt-root ../kt-experiment --device cuda --mode G5 --budget 10
```

Use --budget 20 only after G1 budget20 completes; repeat if needed. G6 is replay only and much cheaper than full search. G5 evaluates two outcome branches per candidate; reduce --chunk-size in a fresh run if OOM. Do not change settings in existing run directories. All modes use separate artifacts/diagnostics/greedy_v1/{smoke,formal}/Gx_b10_s42_n.../report.json with per-task atomic cache (G1 reads cached original paths). Same command resumes. Report includes matched student-cluster bootstrap, direct/weak target practice rates, adjacent repetitions, top actions and HHI, first-success cumulative rates, weak-count strata; G2–G5 compare common unpracticed probes after excluding union of paths. G6 reports qDKT vs DIMKT deltas and response disagreement. No actual learning causal claims. Direct non-target action is not necessarily unrelated in a knowledge graph. G5 tests a different feedback model and matching expected objective, not fixed-action causal isolation. No formal simulator acceptance thresholds chosen after observing results.

Implementation has not been run against local CUDA resources by authoring assistant.

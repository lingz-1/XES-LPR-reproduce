# Active experiment protocol: qDKT v2

User decision: switch primary simulator and evaluator to frozen qDKT epoch5 after DIMKT G1/G4/G5/G6 diagnostics. This supersedes DIMKT as the active experimental configuration; historical v1 protocol and results remain unchanged. No further G2/G3 diagnostics. qDKT is not proven causally reliable.

Retain student splits, official windows, >=20 distinct KCs, prefix floor60%, target suffix floor80%, support maps, threshold 0.5, fixed 10/20 budgets, continuous reward, Random and privileged full Greedy. Re-audit all train/valid windows using qDKT, including those excluded by DIMKT. No test access or retraining. Effective task counts are not yet known. The qDKT Greedy adapter uses the original linear output head restricted to diagnostic probe indices; acceptance checks compare batched and sequential gains. New scripts and output roots leave old src and P4 source hashes unchanged.

```powershell
python -u scripts/audit_qdkt_tasks.py --kt-root ../kt-experiment --device cuda
python -u scripts/check_qdkt_environment.py --kt-root ../kt-experiment --device cuda --cases 8
python -u scripts/run_qdkt_baselines.py --kt-root ../kt-experiment --device cuda --budget 10 --smoke
python -u scripts/run_qdkt_baselines.py --kt-root ../kt-experiment --device cuda --budget 10
python -u scripts/run_qdkt_baselines.py --kt-root ../kt-experiment --device cuda --budget 20
```

Outputs: artifacts/tasks/v2_qdkt_window and artifacts/baselines/v2_qdkt_window. DIMKT v1 and diagnostic artifacts preserved. Model-specific cohorts differ, so do not interpret raw aggregate Ep differences as paired comparisons. Local GPU execution pending. The smoke and environment checks are migration acceptance, not a new reliability diagnostic campaign.

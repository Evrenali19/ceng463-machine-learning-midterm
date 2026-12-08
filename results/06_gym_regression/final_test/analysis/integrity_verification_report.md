# Phase 8 — integrity and hash verification report

| check | result | detail |
|---|---|---|
| execution record status COMPLETED, no failure record | PASS |  |
| one-time outputs unchanged since execution (SHA-256 vs execution record) | PASS | [] |
| one-time outputs are read-only | PASS | [] |
| manifest copy = frozen pre-test manifest = execution record | PASS | a193dc4113780055d3cb4f715cec725eb715b4313d221384f0f0bcc470d1431f |
| selection frozen before test access; official model Random Forest | PASS | {'frozen': '2026-12-06T07:16:58+00:00', 'test_started': '2026-12-06T07:19:17+00:00'} |
| model artifacts unchanged (no refit / retuning after test access) | PASS | {'dummy': True, 'ols': True, 'ridge': True, 'lasso': True, 'decision_tree': True, 'random_forest': True} |
| saved metrics equal metrics recomputed from saved predictions | PASS | {'dummy': np.float64(4.058264835293812e-11), 'ols': np.float64(4.1444181420047244e-11), 'ridge': np.float64(5.000089231543825e-11), 'lasso': np.float64(5.000089 |
| independent sklearn recomputation of MAE and R² | PASS | {'dummy': np.float64(4.6530557185064936e-11), 'ols': np.float64(1.7467027824125125e-11), 'ridge': np.float64(9.373501974607734e-12), 'lasso': np.float64(3.40253 |
| evaluated rows = test partition of the frozen split manifest, chronological | PASS | 9304 |
| every test row evaluated exactly once per model; identical rows for all six models | PASS |  |
| predictions aligned with the correct target values; residual = actual - predicted | PASS |  |
| each model evaluated exactly once | PASS |  |
| no allow_test call outside the one-time entry points | PASS | [] |
| Phase 6 outputs unchanged (phase6_provenance) | PASS | [] |
| independent audit outputs unchanged | PASS | [] |
| classification Phase 7B one-time outputs unchanged | PASS | [] |
| Phase 1-6 files equal the Phase 7A record | PASS |  |
| one-time guard active (EXECUTION_STARTED.json present) | PASS |  |

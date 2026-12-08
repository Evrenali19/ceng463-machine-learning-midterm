# Phase 7B — integrity and hash verification report

| check | result | detail |
|---|---|---|
| execution record status COMPLETED | PASS | COMPLETED |
| one-time outputs unchanged since execution (SHA-256 vs execution record) | PASS | [] |
| one-time outputs are read-only | PASS | [] |
| final approved manifest copy equals the frozen pre-test manifest | PASS | ed4de79a008b4e505a40c7018ff4afb33d60d8c3cca96bda052b69b72a95409d |
| model selected before test access | PASS | {'selection_frozen_utc': '2026-12-05T20:06:49+00:00', 'test_started_utc': '2026-12-05T20:10:41+00:00'} |
| model artifacts unchanged (no refit / tuning after test access) | PASS | {'logistic_regression': True, 'knn': True, 'decision_tree': True, 'random_forest': True, 'gradient_boosting': True} |
| saved metrics equal metrics recomputed from saved predictions | PASS | {'logistic_regression': np.float64(0.0), 'knn': np.float64(0.0), 'decision_tree': np.float64(0.0), 'random_forest': np.float64(0.0), 'gradient_boosting': np.flo |
| per-class metrics recomputed | PASS |  |
| confusion matrices consistent (TP+FN+FP+TN = 1,664) | PASS |  |
| identical evaluation rows and labels for every candidate | PASS | 1664 |
| evaluated rows = test partition of the frozen split manifest | PASS | 1664 test rows in manifest |
| each candidate evaluated exactly once | PASS |  |
| no allow_test call outside src/run_phase7b.py (test labels never used for fitting) | PASS | [] |
| Phase 1-6 results and data files unchanged | PASS | 353 |
| Phase 7A deterministic outputs unchanged | PASS | [] |
| selection review outputs unchanged | PASS | [] |
| one-time guard active (EXECUTION_STARTED.json present; run_phase7b refuses any further run) | PASS |  |

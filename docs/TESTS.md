# Verification | Evidence before completion

Run from the root with the virtual environment active. Define the npm scripts when scaffolding.

```bash
python -m pip check
python -m ruff check backend
python -m pytest -q backend/tests
(cd frontend && npm ci && npm run lint && npm run typecheck && npm run test:ci && npm run build)
git status --short
```

| Test | Required observation |
|---|---|
| Split integrity | All IDs used exactly once across splits, deterministic hashes, no target-derived columns |
| Client isolation | Disallow raw CSV and shard access in coordinator tests. Trace client loader paths and inspect message keys |
| Transform parity | Center vector maps to zeros. Asymmetric input detects swapped columns. Saved and API scores agree within 1e-6 on CPU |
| Training | Singleton batch works. Loss finite, weights change, scoring has no gradients |
| Aggregation | Unequal-count oracle yields 5. Missing reply fails the round. Next-round state equals previous aggregate |
| Metrics | Labels [1,1,0,0], scores [0.9,0.4,0.7,0.1] at 0.5 give TP=FN=FP=TN=1 and F1=0.5 |
| Holdout discipline | Development runner succeeds with test directory unavailable. Frozen evaluator refuses changed checksums |
| API | Duplicate starts return 409. Invalid input returns 422. Unknown ID returns 404. Missing artifact never triggers fallback |
| Recovery | Kill a test worker, inspect failure state, restart API and verify completed history remains |
| UI | Refresh mid-run, disconnect backend, reconnect and check that round numbers remain unique |

## Clean rehearsal

Use a separate clean checkout. Restore locked dependencies, prepare data, build both partitions, execute a two-round comparison and verify persisted results via browser. Record times and versions. Run the full frozen study separately. Keep screenshots and logs with exact run IDs. If a check fails, preserve the failing inputs, reproduce, fix and rerun the check plus neighboring tests.

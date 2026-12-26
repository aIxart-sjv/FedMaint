# Architecture | Who can read what

```mermaid
flowchart TD
  UI[React dashboard] --> API[FastAPI]
  API --> DB[(SQLite)]
  API --> W[Training worker]
  W --> S[Flower coordinator]
  S -->|Global weights| C[Four client apps]
  C -->|Weights and counts| S
  D[One shard per client] --> C
  S --> A[Checkpoint store]
  A --> E[Offline evaluator]
  E --> DB
  A --> I[Inference service]
  API --> I
```

## Proposed layout

| Path | Responsibility |
|---|---|
| backend/cli.py and configs/main.json | Commands and validated experiment defaults |
| backend/data_tools/ | Fetch, inspect, split and write shards offline |
| backend/ml/ | Feature contract, MLP, fit, metrics and checkpoint I/O |
| backend/fl/ | Flower app configuration, client factory, strategy and round hooks |
| backend/jobs/ | Worker entry point, event persistence, failure handling |
| backend/app/ | FastAPI schemas, routers, SQLite repository and inference |
| backend/tests/ | Unit, integration and simulation tests |
| frontend/src/ | api, types, hooks, pages and chart components |
| runtime/ | Private raw source, shards, holdouts, DB and immutable run directories |

Preparation sees the complete public source once. Each client resolves only its own shard by immutable scenario and client ID. The coordinator sees weights, sample counts and approved scalar diagnostics. A separate evaluator receives checkpoints and reads validation data. Only final evaluation reads test features and labels. The pooled benchmark has its own loader and never runs inside the coordinator.

Use one local API process and one training subprocess at a time. Run Flower outside the request thread. Persist events after each completed round. Write checkpoint files to temporary paths, rename atomically, then publish the completed record. API inference reads immutable bundles by ID. These are logical boundaries on one machine. They do not enforce hostile-process isolation.

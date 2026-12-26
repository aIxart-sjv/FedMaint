# Roadmap | Build in this order

Commands below define interfaces to implement. They become runnable as each milestone lands. Run from the repository root unless indicated. Record any verified platform-specific replacements in README.

## 0 · Bootstrap

Inspect git status, available Python versions, node, npm, CPU and memory. On Arch use an isolated Python 3.11 environment if compatible. Never modify system Python. Initialize Git only if needed. Start with these Bash commands in a fresh repository with the required executables available.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install fastapi uvicorn pytest httpx ruff
npm create vite@latest frontend -- --template react-ts
(cd frontend && npm install && npm run build)
```

Create backend package initializers and a health route. Add a health test. Resolve ML dependencies including Flower simulation support in the environment, check imports and run pip check. Lock the working environment and commit the npm lockfile. Ignore .venv, node_modules, dist, caches, local data, secrets, SQLite files and runtime artifacts.

**Gate** — launch with `python -m uvicorn backend.app.main:app --port 8000` and, in another terminal, `cd frontend && npm run dev`. Verify `curl -fsS http://127.0.0.1:8000/api/health`, browser load, frontend build and pytest.

## 1 · Inspect and split

Implement `python -m backend.cli prepare --seed 42` following DATA. Download from UCI or accept an explicit local CSV path. Audit before transforming. Save manifest and split membership privately.

**Gate** — rerunning produces identical membership hashes. Verify counts, disjointness and exact feature order.

## 2 · Create factories

Implement `python -m backend.cli partition --mode both`. Export four local shards per scenario and a small summary for the dashboard.

**Gate** — run invariant tests and compare actual distributions. Check no validation or test IDs appear in any training shard.

## 3 · Train independent models

Implement shared network, loader, training and evaluation functions per FEDERATION. Run `python -m backend.cli train --method local --mode iid --epochs 2`.

**Gate** — four distinct checkpoints, finite validation metrics, repeatable prediction after reload. Explain false negatives.

## 4 · Train pooled model

Run `python -m backend.cli train --method centralized --epochs 2` in the separate benchmark process. Use identical initial weights and feature transforms.

**Gate** — pooled count equals the four shard counts combined. Compare against always predicting normal on validation.

## 5 · Integrate Flower

Run `python -m backend.cli train --method fedavg --mode iid --rounds 2 --local-epochs 1`. Repeat with noniid. Follow FEDERATION.

**Gate** — four unique replies in each round, actual aggregation matches independent arithmetic, round two starts from round one's aggregate, and final weights reload.

## 6 · Automate comparisons

Implement `python -m backend.cli compare --config configs/main.json --split validation` using EXPERIMENTS. Generate JSON, CSV and plots from persisted results.

**Gate** — complete one paired seed for both scenarios. Reject mismatched split hashes. Keep test locked.

## 7 · Wire the backend

Implement API in contract order. Reuse CLI services. Add the worker, migrations and durable status updates. Start a short job through HTTP.

**Gate** — health responds during training, status advances, history survives restart, prediction matches offline inference.

## 8 · Integrate dashboard

Implement DASHBOARD using real API data. Start with history and run detail, then controls, comparison and inference.

**Gate** — launch a two-round job in the browser, refresh mid-run, inspect the saved chart and submit a valid and invalid prediction.

## 9 · Freeze and verify

Run TESTS on a clean checkout. Freeze the protocol, train the full seed matrix on development data, then run `python -m backend.cli evaluate --manifest runtime/frozen.json --split test` once on all frozen checkpoints.

**Gate** — archive the manifest, outcomes, test counts and exact environment. Verify every plotted point against storage.

## 10 · Deliver

Follow DELIVERY. Replace README setup proposals with verified commands, keep agent guidance available, and rehearse from a second machine.

**Gate** — both students can run and explain the demo, identify limitations and trace a reported number back to its saved run.

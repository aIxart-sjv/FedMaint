# FedMaint

**Federated Learning-Based Predictive Maintenance System for Industrial Equipment**

**Research question** — When four simulated factories (`F1`–`F4`) have different operating conditions (tool-wear skew), how much failure detection performance (Average Precision, AP) does Flower FedAvg retain relative to pooled training, and does it improve on independent local models?

FedMaint classifies a record's current `Machine failure` label from five physical sensor readings (`UCI AI4I 2020`, CC BY 4.0). It is a **snapshot classifier** with uncalibrated scores (`pos_weight=10.0`), not a future-horizon time forecast.

> **Status**: Phases 0–10 implemented and verified locally. Full semester report, 5-minute demo script, and viva rehearsal guide live in [docs/REPORT.md](docs/REPORT.md). Agent rules and implementation history live in [AGENTS.md](AGENTS.md) and [PROGRESS.md](PROGRESS.md).

---

## Verified Headline Results (`configs/main.json`, `seeds=[11, 22, 33]`)

One-time held-out **test** evaluation (`1,500` rows, `51` failures, frozen validation-selected thresholds, `manifest_hash=97faa618ca9cf29271b4b89b6d5315f92198ef9a3fa786ca62707a045437824e`):

| Method / Scenario | Validation AP (mean ± std) | Test AP (mean ± std) | Test Recall | Test FN / FP |
|---|---:|---:|---:|---:|
| Always normal (`thr=0.50`) | `0.0340 ± 0.0000` | `0.0340 ± 0.0000` | `0.00%` | `51.0 / 0.0` |
| Centralized (pooled, `n=3`) | `0.5855 ± 0.0131` | `0.4521 ± 0.0169` | `50.33%` | `25.3 / 33.0` |
| IID mean local (`n=3` seed means) | `0.3966 ± 0.0227` | `0.3683 ± 0.0190` | `41.18%` | `30.0 / 31.8` |
| IID FedAvg (`n=3`) | `0.3981 ± 0.0284` | `0.3705 ± 0.0205` (`81.9%` pooled) | `39.87%` | `30.7 / 26.3` |
| Non-IID mean local (`n=3` seed means) | `0.3746 ± 0.0156` | `0.3237 ± 0.0171` | `37.25%` | `32.0 / 32.3` |
| Non-IID FedAvg (`n=3`) | `0.3960 ± 0.0153` | `0.3581 ± 0.0093` (`79.2%` pooled) | `33.99%` | `33.7 / 18.3` |

- **Non-IID paired gain over mean local (test)**: **`+0.0344 ± 0.0078`** (positive on all 3 seeds).
- **Non-IID − IID global AP (test)**: **`-0.0124 ± 0.0122`** (`n=3`, training variability only).
- Curated outputs: [validation CSV](reports/results/validation_main_v1_results.csv), [test CSV](reports/results/test_main_v1_frozen_results.csv), [summary JSON](reports/results/main_v1_summary.json), [charts](reports/charts/), [screenshots](reports/screenshots/).

---

## Architecture & Training Flow

```mermaid
flowchart LR
  UI["React + Vite + Recharts"] --> API["FastAPI (:8000)"]
  API --> DB[("SQLite WAL")]
  API --> W["Training Worker"]
  W --> S["StrictFedAvg (Flower 1.47.0)"]
  S <-->|"weights & counts only"| C["4 ClientApps (F1..F4)"]
  D["Private shards F1..F4.csv"] --> C
  S --> CK["Immutable Checkpoints"]
  CK --> EV["Offline Evaluator"]
  EV --> DB
  CK --> INF["Inference Service"]
  API --> INF
```

```mermaid
flowchart TD
  P["prepare --seed 42"] --> PA["partition --mode both"]
  PA --> L["train --method local"]
  PA --> CE["train --method centralized (separate loader)"]
  PA --> F["train --method fedavg (Flower ClientApp/ServerApp)"]
  L & CE & F --> CMP["compare --config configs/main.json --split validation"]
  CMP --> FR["freeze --group-id <id> --output runtime/frozen.json"]
  FR --> EVT["evaluate --manifest runtime/frozen.json --split test (one-time)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/REPORT.md](docs/REPORT.md) for the complete sequence diagram and boundary rules.

---

## Verified Environment & Hardware

| Component | Verified version / spec |
|---|---|
| OS / Kernel | Arch Linux (`Linux-7.3.4-arch1-2-x86_64-with-glibc2.44`) |
| CPU / RAM | Intel Core i7-12700H (`14` cores / `20` logical threads), `15 GiB` RAM (CPU-only execution) |
| Python | `3.11.16` in isolated `.venv/` (system Python untouched) |
| ML / FL stack | `torch==2.16.0+cpu`, `flwr[simulation]==1.47.0`, `ray==2.56.0`, `scikit-learn==1.9.1`, `pandas==3.1.2`, `numpy==2.4.6`, `matplotlib==3.11.2` |
| Backend stack | `fastapi==0.138.2`, `uvicorn==0.49.0`, `starlette==1.3.1`, `httpx==0.29.0`, `pytest==9.2.0`, `ruff==0.17.8` |
| Frontend stack | Node `v26.13.1`, npm `12.2.2`, Vite `8.4.4`, React `19.3.1`, TypeScript `7.0.2`, Tailwind CSS `4.3.5`, Recharts `3.11.3`, Vitest `5.1.2`, Oxlint `1.98.0` |

Dependencies are locked in [requirements.lock](requirements.lock) and [frontend/package-lock.json](frontend/package-lock.json).

---

## Setup & Verified Commands

Run all commands from the repository root.

### 1. Install dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
python -m pip check
(cd frontend && npm ci)
```

### 2. Prepare dataset and four factory shards

```bash
.venv/bin/python -m backend.cli prepare --seed 42
.venv/bin/python -m backend.cli partition --mode both
```

### 3. Train individual methods (validation only)

```bash
.venv/bin/python -m backend.cli train --method local --mode iid --epochs 2
.venv/bin/python -m backend.cli train --method centralized --epochs 2
.venv/bin/python -m backend.cli train --method fedavg --mode iid --rounds 2 --local-epochs 1
.venv/bin/python -m backend.cli train --method fedavg --mode noniid --rounds 2 --local-epochs 1
```

### 4. Paired comparison, freeze, and one-time test evaluation

```bash
# Single-seed validation smoke check (~1m10s for 20 epochs / 20 rounds on i7-12700H)
.venv/bin/python -m backend.cli compare --config configs/main.json --split validation --seed 11

# Full canonical 3-seed validation study (~3m04s, 33 final checkpoints)
.venv/bin/python -m backend.cli compare --config configs/main.json --split validation

# Freeze completed comparison and run one-time held-out test evaluation
# (Already executed once for main-v1; evaluate refuses to overwrite an existing archive.)
.venv/bin/python -m backend.cli freeze --group-id <GROUP_ID> --output runtime/frozen.json
.venv/bin/python -m backend.cli evaluate --manifest runtime/frozen.json --split test
```

### 5. Run all automated checks

```bash
.venv/bin/python -m pip check
.venv/bin/python -m ruff check backend scripts
.venv/bin/python -m pytest -q backend/tests
(cd frontend && npm run lint && npm run typecheck && npm run test:ci && npm run build)
```

### 6. Run the API and dashboard

Terminal 1 (FastAPI + SQLite WAL):
```bash
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Vite dev server with `/api` proxy):
```bash
cd frontend && npm run dev
```

Health check:
```bash
curl -fsS http://127.0.0.1:8000/api/health
```

### 7. Verify the local offline demo bundle

The gitignored offline bundle at `runtime/demo_bundle/` contains the verified seed-11 Non-IID FedAvg checkpoint (`fedavg-noniid-s11-e20-20261224T090036Z-af9861cc-global`), matching `ai4i-fixed-v1` transform contract, 20-round aggregate validation history, and SHA-256 manifest. Test offline loading with zero server or database:

```bash
.venv/bin/python scripts/verify_demo_bundle.py --bundle-dir runtime/demo_bundle
```

### Observed runtimes (Intel i7-12700H, CPU float32)

| Task | Measured time |
|---|---:|
| 2-epoch centralized / local smoke run | `< 1 s` |
| 20-round Flower FedAvg run (1 seed, 4 clients) | `~25–29 s` |
| 1-seed paired comparison (`main-v1`, 20 epochs / rounds) | `~1m 10s` |
| Full 3-seed paired comparison (`main-v1`, 33 checkpoints) | `~3m 04s` |
| Full `pytest` backend suite (`42` tests) | `~1m 20s` |
| Frontend `lint + typecheck + test:ci + build` | `< 2 s` |

---

## Troubleshooting

- **Missing `.venv` or PyTorch CUDA download**: Always pass `--extra-index-url https://download.pytorch.org/whl/cpu` when installing from `requirements.lock` so CPU `torch==2.16.0+cpu` resolves instead of multi-GB CUDA wheels.
- **HTTP `409` on `POST /api/runs`**: Only one training worker subprocess runs at a time. Wait for the active job to finish, or restart `uvicorn` so dead-PID orphan reconciliation marks a crashed job `failed`.
- **Flower / Ray deprecation logs**: `flwr 1.47.0` logs runtime deprecation notices recommending `flwr run` and `Message(..., reply_to=msg)`. Programmatic `run_simulation` works cleanly and is intentional for CLI/API orchestration.
- **Pytest warnings**: `pytest` emits 4 known non-blocking deprecation warnings (2 Starlette/anyio `httpx` warnings, 2 Click/Typer warnings).
- **`evaluate --split test` refuses to run**: By design, test evaluation refuses tampered manifests/checkpoints and refuses overwriting an existing archive in `runtime/frozen_eval/`.
- **Dashboard `Overview` / `Factories` metrics after test evaluation**: Fixed in Phase 10 so UI development cards explicitly filter `split === 'validation'`.

---

## Dataset Attribution & Git Exclusions

- **Attribution**: *AI4I 2020 Predictive Maintenance Dataset* [Dataset] (2020), UCI Machine Learning Repository, `DOI: 10.24432/C5HS5C`, **CC BY 4.0**. Matzka, S. (2020), IEEE AI4I 2020, `DOI: 10.1109/AI4I49448.2020.00023`.
- **Tracked vs excluded**: Configuration (`configs/`), lockfiles, source, tests, documentation, curated aggregate CSVs (`reports/results/*.csv`), charts (`reports/charts/`), and screenshots (`reports/screenshots/`) are safe to commit. Private `runtime/` data (raw CSV, factory shards `F1.csv`–`F4.csv`, split memberships, SQLite DB, checkpoints, offline `demo_bundle/`), `.venv/`, and `node_modules/` remain strictly gitignored.

---

## Reading Order & Agent Guidance

1. [AGENTS.md](AGENTS.md) and [PROGRESS.md](PROGRESS.md) — persistent rules and complete phase ledger
2. [docs/REPORT.md](docs/REPORT.md) — final semester report, 5-minute demo script, and viva answers
3. [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
4. [docs/DATA.md](docs/DATA.md), [docs/FEDERATION.md](docs/FEDERATION.md), and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
5. [docs/API.md](docs/API.md), [docs/DASHBOARD.md](docs/DASHBOARD.md), [docs/TESTS.md](docs/TESTS.md), and [docs/DELIVERY.md](docs/DELIVERY.md)

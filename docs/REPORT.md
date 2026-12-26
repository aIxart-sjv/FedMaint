# FedMaint | Semester Report, Five-Minute Demo & Viva Guide

> **Evaluation notice**: All development decisions and dashboard views use the **validation** split (`1,500` rows, `51` positives). The **held-out test** split (`1,500` rows, `51` positives) was evaluated **once** in Phase 9 against the frozen manifest `runtime/frozen.json` (`manifest_hash=97faa618ca9cf29271b4b89b6d5315f92198ef9a3fa786ca62707a045437824e`, UTC `2026-12-24T09:03:22.920942Z`). Three seeds (`[11, 22, 33]`) measure training variability only, not split variability or formal statistical significance.

---

## 1. Abstract

FedMaint investigates how well sample-weighted Federated Averaging (**FedAvg**, implemented with Flower `1.47.0`) detects industrial machine failures across four simulated factories (`F1`–`F4`) without pooling raw sensor records. Using the public **UCI AI4I 2020 Predictive Maintenance Dataset** (`10,000` records, `339` failures, `3.39%` positive rate), we compare independent local MLPs, Flower FedAvg, and a separate centralized pooled benchmark under both **IID** (label-stratified) and **Non-IID** (tool-wear-skewed) partitions across three seeds (`[11, 22, 33]`, 20 epochs / 20 rounds × 1 local epoch).

On the **one-time frozen held-out test split** (`1,500` rows, `51` failures, frozen validation-selected thresholds):
- Always predicting normal achieves `96.60%` accuracy while missing all 51 failures (`AP = 0.0340`).
- Centralized pooled training leads with **`AP = 0.4521 ± 0.0169`** (mean `FN = 25.3`, `FP = 33.0`).
- Under **IID**, FedAvg (`AP = 0.3705 ± 0.0205`, **`81.9%`** of pooled AP) roughly matches the mean local model (`+0.0021 ± 0.0016`, `global − pooled = -0.0816 ± 0.0128`).
- Under **Non-IID tool-wear skew**, FedAvg (`AP = 0.3581 ± 0.0093`, **`79.2%`** of pooled AP) improves substantially over the mean local model on every seed (**`+0.0344 ± 0.0078`**; individual seed gains `+0.0412`, `+0.0259`, `+0.0363`), while dropping only **`-0.0124 ± 0.0122`** relative to IID FedAvg.

---

## 2. Problem

In predictive maintenance, **missed failures (false negatives, FN)** cause unplanned downtime, damaged tooling, or safety risks, whereas **false alarms (false positives, FP)** trigger unnecessary inspections and operator fatigue. Because failures represent only `3.39%` of AI4I 2020 records, raw accuracy is misleading: a trivial `always_normal` classifier hits `96.60%` accuracy on both validation and test while catching `0` of `51` failures.

**Snapshot target definition**: FedMaint maps five concurrent physical sensor readings (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) to the record's current binary `Machine failure` label. It is **not** a time-horizon forecast (such as "failure within 24 hours"), which would require timestamped per-machine histories and a future-outcome definition.

---

## 3. Related Work & Verified Sources

1. **Dataset — UCI AI4I 2020 Predictive Maintenance Dataset**: *AI4I 2020 Predictive Maintenance Dataset* [Dataset] (2020), UCI Machine Learning Repository, `DOI: 10.24432/C5HS5C`, licensed **CC BY 4.0**. Introductory paper: Matzka, S. (2020), *"Explainable Artificial Intelligence for Predictive Maintenance Applications,"* IEEE AI4I 2020, `DOI: 10.1109/AI4I49448.2020.00023`. Raw file downloaded from the official UCI ZIP (`ai4i2020.csv`, `522,048` bytes, `sha256=dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`). Retrieved `2026-12-20T18:23:37.771651Z`.
2. **Algorithm — Federated Averaging (FedAvg)**: McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Arcas, B. A. y (2017), *"Communication-Efficient Learning of Deep Networks from Decentralized Data,"* AISTATS 2017, PMLR 54:1273–1282 ([proceedings.mlr.press/v54/mcmahan17a.html](https://proceedings.mlr.press/v54/mcmahan17a.html)). FedAvg averages client parameter updates weighted by each client's local sample count `n_i`.
3. **Framework — Flower `1.47.0`**: Flower Framework Documentation ([flower.ai/docs/framework/](https://flower.ai/docs/framework/)). Verified locally against installed `flwr[simulation]==1.47.0` (`ClientApp`, `ServerApp`, `Grid`, `ArrayRecord`, `MetricRecord`, `FedAvg`, `run_simulation` over Ray `2.56.0` on CPU).

---

## 4. Architecture

### System boundary diagram

```mermaid
flowchart TD
  subgraph Prep["Offline preparation (sees full source once)"]
    RAW["UCI ai4i2020.csv (522,048 B)"] --> AUDIT["Audit & fixed contract ai4i-fixed-v1"]
    AUDIT --> SPLIT["Stratified split (seeds 42 / 43)"]
    SPLIT --> SHARDS["4 local shards / scenario (F1..F4, mode 0600)"]
    SPLIT --> HOLD["Private validation & locked test membership"]
  end

  subgraph Train["Isolated training worker (CPU subprocess)"]
    SHARDS --> CLIENTS["Flower ClientApps (0..3 -> F1..F4)"]
    CLIENTS -->|"weights, n_i, scalar loss"| STRAT["StrictFedAvg -> Flower FedAvg"]
    STRAT -->|"global ArrayRecord"| CLIENTS
    POOL["Separate centralized.py (pools 4 train shards)"]
  end

  subgraph App["API, storage & dashboard"]
    UI["React + Vite + Recharts UI"] --> API["FastAPI (port 8000)"]
    API --> DB[("SQLite WAL (fedmaint.sqlite3)")]
    API --> W["Worker launcher (single active job -> 409)"]
    W --> STRAT
    STRAT --> CKPT["Immutable checkpoints (weights_only=True)"]
    CKPT --> EVAL["Offline evaluator (val; test frozen once)"]
    EVAL --> DB
    CKPT --> INF["Inference service (/api/predict)"]
    API --> INF
  end
```

### Trace of one Flower FedAvg round (`backend/fl/`)

```mermaid
sequenceDiagram
  participant S as ServerApp / StrictFedAvg
  participant G as Flower Grid (Ray CPU)
  participant C as ClientApps (F1..F4)
  participant E as Offline Evaluator

  S->>G: Broadcast round-r ArrayRecord + config (seed, round_no, local_epochs)
  G->>C: Dispatch to partition IDs 0..3 (mapped to F1..F4)
  Note over C: Load ONLY own F{k}.csv shard, reset Adam, fit E=1 local epoch
  C-->>G: Updated float32 state tensors + num_examples + scalar loss/steps/time
  G-->>S: Collect replies
  Note over S: Verify exact 4 unique replies, zero errors, allowed keys, finiteness & round continuity
  Note over S: Delegate weighted sum(n_i * w_i) / sum(n_i) to Flower super().aggregate_train
  S->>E: Snapshot aggregate, evaluate on validation split, write events/round_r.json atomically
  E-->>S: Next round initializes from round-r aggregate state hash
```

These are **logical boundaries on one machine**, not hostile-process cryptographic isolation. No client rows enter coordinator inputs, round events, logs, SQLite tables, or HTTP responses.

---

## 5. Implementation

### Feature contract (`backend/ml/features.py`, `TRANSFORM_VERSION = "ai4i-fixed-v1"`)

| CSV column | API key | Unit | Fixed transform | Raw range (`audit.json`) |
|---|---|---|---|---|
| `Air temperature [K]` | `air_temperature` | K | `(x − 300) / 5` | `[295.3, 304.5]` |
| `Process temperature [K]` | `process_temperature` | K | `(x − 310) / 5` | `[305.7, 313.8]` |
| `Rotational speed [rpm]` | `rotational_speed` | rpm | `(x − 1500) / 500` | `[1168.0, 2886.0]` |
| `Torque [Nm]` | `torque` | Nm | `(x − 40) / 20` | `[3.8, 76.6]` |
| `Tool wear [min]` | `tool_wear` | min | `(x − 100) / 100` | `[0.0, 253.0]` |

The neutral vector `[300, 310, 1500, 40, 100]` maps exactly to five zeros. Fixed constants eliminate pooled scalers so all four clients operate in identical feature coordinates.

**Excluded columns** (physically omitted from factory shards `F1.csv`–`F4.csv`): `UDI` (retained only inside private split membership checks), `Product ID`, `Type`, and all five failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). Pre-transform audit found **27 rows** where `Machine failure` disagrees with `OR(TWF, HDF, PWF, OSF, RNF)` (`9` with `target=1` / no flag, `18` with `target=0` / any flag), proving why the target must be read directly and flags excluded.

### Splits, partitions, model, and training budget

- **Dataset audit**: `10,000` rows, `0` missing values, `0` exact/UDI/Product ID duplicates, `10,000` unique 5-feature vectors, `0` cross-split vector overlaps. Raw file begins with a UTF-8 BOM (preserved unmodified on disk).
- **Stratified split** (`stratified-record-v1`, sorted by `UDI` ascending before splitting):
  - `train`: `7,000` rows (`237` failures, `3.39%`), seed `42`
  - `validation`: `1,500` rows (`51` failures, `3.40%`), seed `43`
  - `test`: `1,500` rows (`51` failures, `3.40%`), seed `43` (locked until Phase 9)
  - `split_hash = 1c3101fdb1ec1594fcc8513d22ccb20bb29de232050ea97cebfa0260e1be0386`
- **Factory partitions** (`ai4i-factories-v1`, `F1`–`F4`, training split only):
  - **IID** (seed `44`, `partition_hash = 6f967a76c1f78c1f0aa413e310770958191ea0a4ca002184b3d7ccd3b5e6c587`): `F1=1751 (60)`, `F2=1750 (59)`, `F3=1750 (59)`, `F4=1749 (59)` failures (`3.37%–3.43%`).
  - **Non-IID** (seed `45` tie-breaking sorted by `Tool wear [min]`, never by target, `partition_hash = 3ca62a9bd413eb540deb6152401a94d29624b26588dc4899887bb866ed90315e`):
    - `F1`: `n=1750`, wear `0–52 min` (med `25`), `40` failures (`2.29%`)
    - `F2`: `n=1750`, wear `52–107 min` (med `80`), `43` failures (`2.46%`)
    - `F3`: `n=1750`, wear `107–163 min` (med `135`), `34` failures (`1.94%`)
    - `F4`: `n=1750`, wear `163–253 min` (med `190`), `120` failures (`6.86%`, `50.6%` of all training failures)
- **Model & optimizer** (`backend/ml/model.py`, CPU `float32`): `Linear(5, 32) → ReLU → Linear(32, 16) → ReLU → Linear(16, 1)`, logits squeezed to `[batch]` (never dropping singleton final batch). `BCEWithLogitsLoss(pos_weight=10.0)`, `Adam(lr=0.001)`, `batch_size=64`, deterministic shuffle derived from `(model_seed, client_id, epoch)`. **Adam state resets every epoch / round boundary** across all methods (`round_boundary_epochs=1`) so baselines and FedAvg match optimizer semantics.
- **Shared initialization**: One canonical `state_dict` per seed stored in `runtime/init_states/seed_{11,22,33}.pt` (`c8777420…`, `4633ba89…`, `a46e9450…`).
- **Budget** (`configs/main.json`, `protocol_id=main-v1`): `20` epochs for local/centralized; `20` Flower rounds × `1` local epoch for FedAvg (`2,200` optimizer steps centralized, `2,240` total across 4 clients in FedAvg, `560` per local factory model).
- **Threshold selection**: Selected on the **validation** split by sweeping thresholds to maximize F1 (reported alongside fixed `0.50` in CSV exports). Test evaluation reused every checkpoint's frozen validation-selected threshold **without re-tuning**.
- **Checkpoints & API safety**: `model.pt` stores pure CPU `float32` `state_dict` loaded with `weights_only=True` after verifying `model_sha256` and `transform_version`. SQLite uses `WAL`, `PRAGMA foreign_keys=ON`, `BEGIN IMMEDIATE` single-job reservation (`HTTP 409`), and startup dead-PID orphan reconciliation.

---

## 6. Experimentation

- **Primary metric**: Average Precision (**AP**), appropriate under `3.4%` failure prevalence. Secondary metrics: failure recall, precision, F1, accuracy, TP/FP/TN/FN counts.
- **Paired protocol**: Three model seeds (`[11, 22, 33]`), `33` final models (`3` centralized + `12` IID local + `3` IID FedAvg + `12` Non-IID local + `3` Non-IID FedAvg).
- **Validation convergence** (see [validation_fedavg_convergence.png](../reports/charts/validation_fedavg_convergence.png) and [training_noniid_20r.png](../reports/screenshots/training_noniid_20r.png)):
  - Notable **negative finding (early instability)**: In seed 11 Non-IID FedAvg (`fedavg-noniid-s11-e20-20261224T090036Z-af9861cc`), validation AP dips from `0.1254` at round 1 to `0.0901` at round 2 (`FN=19`, `FP=575` at threshold `0.50`) and `0.1126` at round 3 (`FP=594`), before recovering cleanly (`0.2063` at r4, `0.3204` at r5, `0.3874` at r20 with `FN=32`, `FP=17`, threshold `0.63`).
  - Notable **negative finding (validation-to-test drop)**: Pooled AP fell from `0.5855 ± 0.0131` (validation) to `0.4521 ± 0.0169` (held-out test), illustrating how small `51`-positive evaluation splits fluctuate and why freezing models/thresholds before a single test evaluation is essential.
  - Notable **negative finding (accuracy paradox)**: `always_normal` scores `96.60%` accuracy while missing `100%` of failures (`FN=51/51`, `AP=0.0340`).

### Dashboard snapshots (validation-only views)

| View | Screenshot |
|---|---|
| Overview (seed 33 Non-IID FedAvg, validation) | ![Overview](../reports/screenshots/overview.png) |
| Factories (Non-IID tool-wear skew) | ![Factories Non-IID](../reports/screenshots/factories_noniid.png) |
| Training (20-round Non-IID FedAvg, seed 11) | ![Training 20 rounds](../reports/screenshots/training_noniid_20r.png) |
| Comparison (`cmp-main-v1-s11-22-33-20261224T090003Z-b0a5d1`) | ![Comparison](../reports/screenshots/comparison_main_v1.png) |
| Prediction form (physical units + warnings) | ![Prediction](../reports/screenshots/prediction.png) |

---

## 7. Results & Traceability

### Aggregate comparison (`configs/main.json`, `seeds=[11, 22, 33]`, `1,500` rows, `51` positives)

| Method / Scenario | Validation AP (mean ± std) | Test AP (mean ± std) | Test Recall | Test Acc | Test mean FN / FP |
|---|---:|---:|---:|---:|---:|
| Always normal (`thr=0.50`) | `0.0340 ± 0.0000` | `0.0340 ± 0.0000` | `0.00%` | `96.60%` | `51.0 / 0.0` |
| Centralized pooled (`n=3`) | `0.5855 ± 0.0131` | `0.4521 ± 0.0169` | `50.33%` | `96.11%` | `25.3 / 33.0` |
| IID mean local (`n=3` seed means)* | `0.3966 ± 0.0227` | `0.3683 ± 0.0190` | `41.18%` | `95.88%` | `30.0 / 31.8` |
| IID FedAvg (`n=3`) | `0.3981 ± 0.0284` (`68.0%` pooled) | `0.3705 ± 0.0205` (`81.9%` pooled) | `39.87%` | `96.20%` | `30.7 / 26.3` |
| Non-IID mean local (`n=3` seed means)* | `0.3746 ± 0.0156` | `0.3237 ± 0.0171` | `37.25%` | `95.71%` | `32.0 / 32.3` |
| Non-IID FedAvg (`n=3`) | `0.3960 ± 0.0153` (`67.6%` pooled) | `0.3581 ± 0.0093` (`79.2%` pooled) | `33.99%` | `96.53%` | `33.7 / 18.3` |

\* Across all `12` individual local models on test, sample std is `0.0200` (IID) and `0.0554` (Non-IID). In Non-IID, `F3` (wear `107–163 min`, only `34` training failures) suffered sharply on the common test set: seed 11 `AP=0.2310` (`FN=35`), seed 22 `AP=0.3067` (`FN=33`), seed 33 `AP=0.2070` (`FN=40`).

### Paired differences per seed (`held-out TEST split`, frozen validation thresholds)

| Seed | Scenario | Pooled AP | Mean Local AP | FedAvg AP | Global − Pooled | Global − Mean Local |
|---:|---|---:|---:|---:|---:|---:|
| 11 | IID | `0.4340` | `0.3571` | `0.3588` | `-0.0752` | `+0.0017` |
| 11 | Non-IID | `0.4340` | `0.3087` | `0.3499` | `-0.0841` | `+0.0412` |
| 22 | IID | `0.4674` | `0.3902` | `0.3941` | `-0.0733` | `+0.0039` |
| 22 | Non-IID | `0.4674` | `0.3423` | `0.3682` | `-0.0993` | `+0.0259` |
| 33 | IID | `0.4548` | `0.3577` | `0.3585` | `-0.0963` | `+0.0008` |
| 33 | Non-IID | `0.4548` | `0.3200` | `0.3563` | `-0.0986` | `+0.0363` |
| **Mean ± std (`n=3`)** | **IID** | `0.4521 ± 0.0169` | `0.3683 ± 0.0190` | `0.3705 ± 0.0205` | **`-0.0816 ± 0.0128`** | **`+0.0021 ± 0.0016`** |
| **Mean ± std (`n=3`)** | **Non-IID** | `0.4521 ± 0.0169` | `0.3237 ± 0.0171` | `0.3581 ± 0.0093` | **`-0.0940 ± 0.0085`** | **`+0.0344 ± 0.0078`** |

**Cross-scenario FedAvg shift (test)**: `Non-IID − IID global AP = -0.0124 ± 0.0122` (`n=3`: `-0.0089`, `-0.0260`, `-0.0022`). On **validation**, the same difference was `-0.0022 ± 0.0141`.

### Plots

- Validation: [validation_ap_comparison.png](../reports/charts/validation_ap_comparison.png), [validation_fedavg_convergence.png](../reports/charts/validation_fedavg_convergence.png), [validation_recall_and_fn.png](../reports/charts/validation_recall_and_fn.png)
- Test (one-time frozen): [test_ap_comparison.png](../reports/charts/test_ap_comparison.png), [test_paired_diffs.png](../reports/charts/test_paired_diffs.png) *(known cosmetic defect: upper-right legend overlaps the upper half of Seed 33's purple bar `+0.0363`; preserved unmodified so the one-time frozen archive is not overwritten).*

### Tracing any reported number back to storage

Every metric in this report maps verbatim to [validation_main_v1_results.csv](../reports/results/validation_main_v1_results.csv) (`72` rows), [test_main_v1_frozen_results.csv](../reports/results/test_main_v1_frozen_results.csv) (`72` rows), [main_v1_summary.json](../reports/results/main_v1_summary.json), and local SQLite `runtime/fedmaint.sqlite3`. Example seed-11 Non-IID / pooled traceability chain (from `runtime/frozen.json`):

| Scenario / Method | `model_id` | Frozen val thr | Val AP | SHA-256 prefix |
|---|---|---:|---:|---|
| Pooled centralized | `centralized-s11-e20-20261224T090003Z-b65113af-centralized` | `0.74` | `0.5725` | `cfbc9e1b1f77` |
| Non-IID local F1 | `local-noniid-s11-e20-20261224T090035Z-c566edee-f1` | `0.63` | `0.3729` | `682d333830f5` |
| Non-IID local F2 | `local-noniid-s11-e20-20261224T090035Z-c566edee-f2` | `0.48` | `0.3289` | `65e960f68b22` |
| Non-IID local F3 | `local-noniid-s11-e20-20261224T090035Z-c566edee-f3` | `0.41` | `0.3529` | `51a6a11bdbbd` |
| Non-IID local F4 | `local-noniid-s11-e20-20261224T090035Z-c566edee-f4` | `0.76` | `0.3818` | `c5607718f72e` |
| Non-IID FedAvg *(demo bundle)* | `fedavg-noniid-s11-e20-20261224T090036Z-af9861cc-global` | `0.63` | `0.3874` | `aed641530a2f` |

---

## 8. Limitations & Future Work

1. **Single synthetic source**: AI4I 2020 is a single synthetic dataset (`10,000` rows); results do not transfer directly to real multi-plant telemetry.
2. **Simulated boundaries**: All four clients run inside one local Flower/Ray CPU simulation process — logical isolation only, no network transport security, dropout faults, or heterogeneous hardware.
3. **Small positive counts**: Only `51` failures exist in validation and `51` in test. A single flipped prediction shifts recall by `~2%` (`1/51`), and 3 seeds capture initialization/shuffling variance only (no split variance or hypothesis tests).
4. **Uncalibrated scores**: `BCEWithLogitsLoss(pos_weight=10.0)` shifts logits upward; outputs are labeled **failure scores**, never calibrated failure probabilities.
5. **Privacy / information leakage**: FedAvg avoids sharing raw rows, but model updates can still leak information without formal differential privacy or secure aggregation (neither is implemented).
6. **No forecast horizon**: Snapshot classification cannot warn "failure within 24 hours". Future work should evaluate timestamped equipment histories, multi-step prediction horizons, stateful federated optimizers (e.g., FedOpt/FedProx), probability calibration (e.g., Platt/temperature scaling on validation), and formal privacy mechanisms.

---

## Five-Minute Demo Script

Start backend + frontend before beginning (see [README.md](../README.md#run-the-api-and-dashboard)).

| Time | Action | What to say |
|---|---|---|
| `0:00–0:45` | Open **Overview** (and point to `always_normal` baseline `96.60%`) | Explain the snapshot target (5 sensors → current `Machine failure`) and why predicting "always normal" hits `96.60%` accuracy while missing all `51/51` failures (`AP=0.0340`). |
| `0:45–1:30` | Switch **Factories** between **IID** and **Non-IID** | Show equal failure rates (`3.37%–3.43%`) under IID vs tool-wear skew under Non-IID (`F1: 0–52 min` vs `F4: 163–253 min`, holding `120/237` failures, `6.86%`). |
| `1:30–2:30` | Open **Training**, launch a **2-round** `FedAvg` run (`IID`, `seed=11`, `local_epochs=1`) | Watch `queued → running → succeeded` live polling; explain sample-weighted averaging `sum(n_i * w_i) / sum(n_i)` inside `StrictFedAvg` → Flower `FedAvg`. *(If stalled, show the real status and switch to saved run `fedavg-noniid-s11-e20-20261224T090036Z-af9861cc`.)* |
| `2:30–3:45` | Open **Comparison** (`cmp-main-v1-s11-22-33-20261224T090003Z-b0a5d1`) and inspect a confusion matrix | Note clearly that dashboard charts are **validation**, then cite the one-time frozen **test** findings: Non-IID FedAvg beats mean local by `+0.0344 ± 0.0078` while trailing pooled by `-0.0940 ± 0.0085`. |
| `3:45–4:30` | Open **Prediction**, score neutral `[300, 310, 1500, 40, 100]` then high-wear `[303, 312.5, 1380, 56, 220]` | Explain physical units, fixed transform `ai4i-fixed-v1`, validation-selected threshold (`0.63` on seed-11 Non-IID FedAvg), and why scores are uncalibrated (never "safe to operate"). |
| `4:30–5:00` | Summarize boundaries | Raw rows stay inside local shards `F1.csv`–`F4.csv`; coordinator sees weights, counts, and scalar losses only. Note limitations (synthetic data, 51 positives, no DP/SecAgg, no forecast horizon). |

---

## Viva Rehearsal (Code, Test & Plot Evidence)

1. **Why do failure flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) leak labels?**
   - They encode failure categories directly related to `Machine failure`. In `audit.json`, `27` rows even disagree with `OR(TWF..RNF)` (`9` target=1/no-flag, `18` target=0/with-flag). **Evidence**: `EXCLUDED_COLUMNS` in `backend/ml/features.py`, physical omission in `backend/data_tools/partition.py`, and leakage assertions in `backend/tests/test_partition.py`.
2. **Why do local scalers complicate aggregation?**
   - If each factory standardized using its own mean/std (e.g., `F1` wear mean `25.2 min` vs `F4` mean `190.8 min`), identical raw sensor values would map to completely different input coordinates, making averaged first-layer weights incompatible. **Evidence**: Fixed engineering constants in `backend/ml/features.py` (`TRANSFORM_VERSION = "ai4i-fixed-v1"`), verified so `[300, 310, 1500, 40, 100] → [0, 0, 0, 0, 0]`.
3. **Why do sample counts (`n_i`) weight FedAvg?**
   - Each client's gradient average represents `n_i` examples, so weighting by `n_i / sum(n_j)` keeps the global objective aligned with the combined sample distribution rather than letting a tiny shard dominate. **Evidence**: `StrictFedAvg` in `backend/fl/strategy.py` delegating to Flower's `FedAvg`, and the unequal-count oracle test (`values=[1, 3, 5, 7], counts=[1, 2, 3, 4] → 5.0`) in `backend/tests/test_fl.py`.
4. **Why does common-test performance differ from factory-specific performance?**
   - Each Non-IID factory observes only one wear quartile (e.g., `F3`: `107–163 min`, `34` failures). Its local model lacks examples outside that regime, so its AP collapses on the full-spectrum common test set (`0.2070–0.3067` for `F3`), even if it performs reasonably inside its own band. **Evidence**: `reports/results/test_main_v1_frozen_results.csv` and Non-IID local thresholds on seed 11 (`F3=0.41`, `F2=0.48`, `F1=0.63`, `F4=0.76`).
5. **Why can a global FedAvg model lose to a local model (or pooled training)?**
   - Once-per-epoch weight averaging across heterogeneous distributions introduces client drift, and resetting Adam per round sacrifices adaptive moment estimates — explaining both why FedAvg trails pooled (`-0.08` to `-0.09` AP on test) and why in isolated IID seeds (e.g., seed 11 validation: `global=0.3756` vs `mean_local=0.3775`, `F4` or `F3` individually higher) a local model can slightly beat the global model. **Evidence**: `reports/charts/validation_ap_comparison.png`, `reports/charts/test_paired_diffs.png`, and `reports/results/validation_main_v1_results.csv`.

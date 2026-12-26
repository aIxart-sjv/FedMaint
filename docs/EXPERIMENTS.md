# Experiment plan | What counts as evidence

**Primary outcome** — average precision (AP) for failure on the common test set. Report AP by name. Trapezoidal area under a precision–recall curve can differ.

## Paired design

| Method | Data | Budget per seed |
|---|---|---|
| Always normal | No fitting | Constant zero score |
| Centralized | Pooled training records | 20 epochs once |
| Independent | Each factory separately, both scenarios | 20 epochs per model |
| FedAvg | All four clients, both scenarios | 20 rounds × 1 local epoch |

Use model seeds 11, 22 and 33, fixed data membership and the same architecture. This produces 11 trained final models per seed and 33 in total. Reuse the pooled result across scenarios. Match per-record exposure, report actual optimizer steps and elapsed time. Do not imply equal compute. Use two rounds for smoke tests only.

1. Check training loss and validation AP per epoch or round. Diagnose degenerate predictions and data leakage before freezing. Keep a record of tuning attempts.
2. For every trained model choose the threshold maximizing positive-class F1 on validation over 0.01 through 0.99 in increments of 0.01. Break ties by higher recall then higher threshold. Also report fixed 0.5 performance. Always-normal stays negative.
3. Freeze configuration, code revision, dataset and split hashes, seeds, thresholds and model checksums. Evaluate all models on identical test rows once. Keep dashboard development runs validation-only.
4. Export TP, FP, TN, FN, precision, recall, F1, accuracy, AP, threshold and sample count. Flag undefined metrics and explain the zero-division convention. For a single-class evaluation mark AP unavailable. Show missed failures and false alarms as counts.
5. Within each seed and scenario compare global AP with pooled AP and the unweighted mean of four local AP values. Retain individual local results. Compute paired differences before summarizing mean and sample standard deviation across seeds. Three seeds describe training variability only.
6. Report non-IID minus IID global AP. Inspect wear distributions before attributing changes to partitioning. Never promise that federated training wins.

## Results sheet

Populate from exports. Use one row per model, seed, scenario and split.

| Run | Scenario | Model | Seed | Split | AP | Threshold | Recall | Precision | F1 | Accuracy | FN | FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

Write a short interpretation covering the gap to pooled training, whether every factory benefited on the shared benchmark, and the cost in false alarms. Shared test performance does not measure each factory's own deployment distribution.

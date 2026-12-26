# Delivery | Semester report and demonstration

## Final repository

- [ ] README contains verified install, dataset preparation, simulation, test, API and frontend commands, versions, hardware, runtime and troubleshooting.
- [ ] Include architecture and training flow diagrams, dataset attribution, configuration, lockfiles, results CSV, charts and screenshots. Exclude private runtime files, raw shards, local databases and environments from Git.
- [ ] Keep a separate local demo bundle with a verified checkpoint, matching transform, saved history and checksums. Test offline loading.
- [ ] Confirm both teammates can repeat a run. Record the release commit.

## Report and slide order

1. Abstract — describe the task, four-client simulation, comparison and measured finding after evaluation.
2. Problem — explain why missed failures and false alarms matter. Define the snapshot target.
3. Related work — cite the UCI source, [original FedAvg paper](https://proceedings.mlr.press/v54/mcmahan17a.html) and the Flower documentation used. Verify each claim.
4. Architecture — show offline preparation separately from training and inference. Trace one model update.
5. Implementation — list features, exclusions, partition rules, model, optimizer, budget and threshold selection.
6. Experimentation — show positive counts, seed protocol, AP, confusion matrices and validation convergence. Include negative findings.
7. Results — quantify the paired gap to centralized and independent learning. Discuss the change under wear skew.
8. Limitations — one synthetic source, simulated boundaries, small failure counts, uncalibrated scores, possible information leakage through updates and no forecast horizon. Future work could use timestamped equipment histories.

## Five-minute demo

| Time | Action |
|---|---|
| 0:00–0:45 | Explain the target and show how always predicting normal can miss every failure |
| 0:45–1:30 | Switch factory scenarios and point out differences in wear |
| 1:30–2:30 | Launch two rounds and explain sample-weighted aggregation |
| 2:30–3:45 | Open a clearly identified completed study, compare AP and missed failures |
| 3:45–4:30 | Score one input and explain the threshold and units |
| 4:30–5:00 | State what stays local and what the experiment cannot establish |

If the live run stalls, show its real status and switch to a labeled saved experiment. Never present prior metrics as live output.

## Viva rehearsal

Both students should explain why failure flags leak labels, why local scalers complicate aggregation, why counts weight FedAvg, why common-test performance differs from factory-specific performance, and why a global model can lose to a local one. Demonstrate each answer using the code, a test or an actual plot.

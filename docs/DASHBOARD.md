# Dashboard | React, Vite, TypeScript, Tailwind and Recharts

Build around a selected run ID in the URL. Show the scenario, seed, evaluation split and completion time whenever metrics appear. Start with a neutral background, dark text, consistent method colors and accessible labels. Use amber for warnings and red for failed jobs. Include text alongside color.

1. **Overview** — backend connectivity, latest completed global model, AP, failure recall, missed failures and accuracy. Link to its run. With no data show a first-run action.
2. **Factories** — switch IID and non-IID. Show F1–F4, editable names, counts, failure rates, wear quartiles, latest matching local metrics and last round participation. Distinguish local baselines from per-round training loss.
3. **Training** — choose method, scenario, seed and applicable hyperparameters. Explain defaults and show the training budget. Prevent double submission. Poll every two seconds while active, append new round numbers once and stop on terminal state or navigation. Restore after refresh. Show completed rounds out of requested rounds and actual validation curves.
4. **Comparison** — select compatible group and evaluation split. Include pooled, four locals, global and always-normal rows. Display AP and recall bars, exact table, confusion matrix with actual classes on rows and predicted classes on columns. Show thresholds. Never merge incompatible runs.
5. **Prediction** — select a completed model, label all five fields with units, show inline errors and warnings. Display score, threshold, classification and model ID. Clear stale results on input changes. Avoid “safe to operate” language.
6. **History** — filter and reopen saved runs, including failures. Provide configuration and metrics download from stored data.

Use one typed API module and shared status components. Add keyboard navigation, chart table equivalents, responsive cards and narrow-screen table scrolling. Missing points stay missing. Test empty, slow, offline, failed and successful paths.

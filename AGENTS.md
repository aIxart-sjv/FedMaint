# FedMaint | Instructions for the coding agent

Build a working local prototype in small, tested increments. Read the roadmap and progress log on every new session. Read the relevant specification before editing its component. When given a single consolidated guide, use the matching headings as the same instructions.

- Inspect Git status first. Preserve user edits. Keep changes scoped to the selected phase. Never push, publish, delete existing work or overwrite prior runs without authorization.
- Use Python, PyTorch, Flower, scikit-learn, pandas, NumPy, SQLite, FastAPI and React with Vite, TypeScript, Tailwind and Recharts. Prefer CPU execution. No required cloud services, containers or external model APIs.
- Check the installed Flower release against its matching documentation. Lock compatible dependencies and record successful commands. Never substitute a homegrown averaging loop for Flower in reported runs.
- Separate preparation, client training, coordination, evaluation and inference. No client rows in coordinator inputs, progress events, logs or API responses. The separate pooled benchmark is the only training mode allowed to combine partitions.
- Never fabricate metrics, silently replace missing data, or turn a failed run into a completed run. Label every plot with evaluation split and run identity.
- Keep the final test set inaccessible during development. If a specification changes after evaluation, record that change and disclose any reuse of test results.
- Use small functions, typed boundaries and explicit exceptions. Avoid global mutable training state. Keep dependency changes justified. Document assumptions and significant deviations in PROGRESS.md.
- Finish each phase with changed files, exact commands, observed outcomes, remaining issues, the next phase and one short explanation of what the students need to understand. Mark checks that could not run as unverified.

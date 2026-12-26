# Data protocol | Reproducible simulated factories

Use [UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset). Record retrieval date, source citation, license, CSV filename and SHA-256. Preserve raw bytes. Inspect the expected roughly 10,000 rows, column names, units, missing values, duplicates, ranges, class counts and positive fraction. Stop on schema drift, unexpected missing features or nonbinary targets. Investigate repeated feature vectors and cross-split duplicates. Never silently drop records.

## Single feature contract

| CSV field | API key | Unit | Fixed transform |
|---|---|---|---|
| Air temperature [K] | air_temperature | K | (x − 300) / 5 |
| Process temperature [K] | process_temperature | K | (x − 310) / 5 |
| Rotational speed [rpm] | rotational_speed | rpm | (x − 1500) / 500 |
| Torque [Nm] | torque | Nm | (x − 40) / 20 |
| Tool wear [min] | tool_wear | min | (x − 100) / 100 |

These are proposed engineering constants, fixed before fitting. They avoid a pooled scaler and keep all clients in identical coordinates. Version this ordered transform and use it everywhere. The input [300, 310, 1500, 40, 100] must map to five zeros.

Use Machine failure directly. Exclude UDI, Product ID, Type, TWF, HDF, PWF, OSF and RNF. Never rebuild the target from failure categories. Keep IDs solely for membership checks.

## Split and partition algorithm

1. With scikit-learn stratify by target, hold out 30% using seed 42, then stratify that remainder equally with seed 43 for validation and test. Persist membership by stable source ID, dataset hash and split version. This measures record-level generalization. It cannot establish future-machine performance.
2. IID — shuffle training IDs separately per label using seed 44. Divide each class into four nearly equal chunks with numpy.array_split, combine corresponding chunks, then shuffle within client.
3. Non-IID — use seed 45 to break ties, sort training rows by tool wear and split into four consecutive equal-sized groups. Shuffle within each. This creates operating-condition skew without allocating by outcome.
4. For F1 through F4 record scenario, count, failure count, failure rate and wear quartiles. Verify coverage and pairwise disjointness per scenario. Keep zero-positive clients visible and flag them.
5. Save a manifest of the algorithm, seeds, ordered feature version, source and membership hashes. Do not expose membership lists through HTTP. Changing model seed never repartitions the data.

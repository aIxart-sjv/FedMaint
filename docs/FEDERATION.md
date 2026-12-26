# Training | PyTorch and Flower

## Starting configuration

CPU, float32, five inputs, Linear(5,32), ReLU, Linear(32,16), ReLU, Linear(16,1). Flatten logits to [batch] without dropping the last singleton batch. Use BCEWithLogitsLoss with a fixed experimental positive weight of 10, Adam at 0.001, batch size 64 and shuffled loaders. Apply sigmoid only for scoring. Weighted loss can distort calibration. Display a failure score, never a calibrated probability without separate validation.

Save one initial state per seed and clone it into every method. Seed Python, NumPy, PyTorch and loader generators. Derive shuffle seeds from model seed, client ID and epoch. Recreate Adam at each round boundary for all methods, including equivalent blocks in the baselines. Document that choice. Keep final-round checkpoints for comparison.

## Flower implementation order

1. Verify installed Flower examples for PyTorch simulation at [Flower documentation](https://flower.ai/docs/framework/). Generate or adapt a compatible ClientApp, ServerApp and FedAvg strategy. Use one API generation throughout. Run a minimal simulation before adding telemetry.
2. Configure four logical clients and full participation. Map partition IDs 0–3 to F1–F4. Limit concurrency to available CPU and RAM. Sequential scheduling is acceptable. Never identify a factory by worker process ID.
3. Broadcast common initial arrays and round config. Load tensors by stable keys, check shape and dtype, fit only the designated local shard for E epochs. Return updated weights and unique local training example count. Include only approved scalar training loss and timing diagnostics.
4. Configure Flower FedAvg to weight each returned model by that count. Require four distinct successful updates. Reject missing clients, invalid counts or nonfinite tensors. Discard incomplete rounds and record failure.
5. For each floating tensor calculate the reference result as sum(n_i × w_i) / sum(n_i). Use this only as a test oracle. Values 1, 3, 5, 7 with counts 1, 2, 3, 4 must aggregate to 5. Equal-sized shards alone cannot expose a weighting bug.
6. Snapshot the aggregate after each round. Run the independent validation evaluator and persist its metrics. Send the aggregate back as the next initialization. Check state hashes across this boundary. Do not average client F1 scores to estimate global F1.
7. Save final state_dict, architecture, transform constants and version, ordered units, selected threshold, seed, run ID and checksum. Load only trusted local artifacts. Switch to eval mode and use inference_mode.

If simulation fails, first confirm interpreter, dependency versions, worker import paths, app configuration and available memory. Reduce worker concurrency before changing the experiment. Preserve the Flower traceback and mark the run failed if unresolved.

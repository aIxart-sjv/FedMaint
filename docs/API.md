# API | FastAPI, Pydantic and SQLite

Bind to loopback for the local demo. Allow the exact Vite origin in development. Generate OpenAPI and check the TypeScript client against it. Prefix all routes with /api.

| Method and path | Contract |
|---|---|
| GET /health | 200 with status and database readiness, 503 if unavailable |
| GET /factories?mode=iid | Four IDs, display names, counts, rates, wear summary and partition hash |
| PATCH /factories/{id} | Update display name only, trimmed 1–40 characters. Keep membership immutable |
| POST /runs | Validate configuration, persist queued job, return 202 with run_id and status |
| GET /runs | Paginate by limit and offset, newest first, optional method and status filters |
| GET /runs/{id} | Configuration, status, progress, timestamps, error summary, models and metrics |
| GET /runs/{id}/rounds?after=0 | Ordered completed rounds with validation metrics, elapsed time and client diagnostics |
| GET /comparisons/{group_id} | Compatible model rows, split, scenario and seed metadata |
| POST /predict | Score one record using an explicit completed model ID |

### Start request

```json
{"method":"fedavg","mode":"iid","rounds":20,"local_epochs":1,"batch_size":64,"learning_rate":0.001,"seed":11}
```

Accept iid or noniid. Bound rounds to 1–100, local epochs to 1–10, batch size to 8–512 and learning rate to (0, 0.1]. For local require mode and epochs, for centralized require epochs and omit mode. For compare accept a registered protocol ID and seed. Disallow arbitrary file paths, extra fields and test-split requests. Return 409 for an active worker, 404 for unknown IDs, 422 for invalid data and 409 for an incomplete model.

### Prediction request

```json
{"model_id":"replace-with-saved-id","air_temperature":300.5,"process_temperature":310.2,"rotational_speed":1500,"torque":40.0,"tool_wear":120}
```

Reject nonfinite values, nonpositive Kelvin temperatures or speed, and negative wear or torque for this dataset. Warn when values exceed the documented training envelope. Return model_id, run_id, failure_score, threshold, predicted_failure, warnings and transform_version. Use score >= threshold. Explain that this is a snapshot classifier. Never silently select another model.

### Persistence

- factories(id PK, display_name), partitions(hash, factory_id, mode, summary_json), unique on hash and factory_id.
- runs(id PK, group_id, config_json, split_hash, status, started_at, ended_at, error). Store UTC times and a configuration snapshot.
- rounds(run_id, round_no, metrics_json, elapsed_ms), unique per run and round. client_events references the same pair and adds factory_id, count and loss.
- models(id PK, run_id, factory_id nullable, artifact_path, checksum, threshold, transform_version). evaluations(model_id, split, threshold_policy, metrics_json) with a composite unique key.

Enable foreign keys per connection. Apply versioned migrations. Use a short transaction to reserve the single worker. Transition queued → running → succeeded or failed. Store sanitized failure details. Reconcile orphaned jobs on restart before accepting new work. Keep completed runs immutable. Register CLI and HTTP outputs through the same repository so comparison history is consistent.

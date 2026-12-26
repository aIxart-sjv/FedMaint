export type PartitionMode = 'iid' | 'noniid'
export type RunMethod = 'fedavg' | 'local' | 'centralized' | 'compare'
export type RunStatus = 'queued' | 'running' | 'succeeded' | 'failed'

export interface HealthResponse {
  status: string
  database: string
  database_mode: string
  detail: string | null
}

export interface WearSummary {
  unit: string
  min: number
  p25: number
  median: number
  p75: number
  max: number
  mean: number
}

export interface FactorySummary {
  id: string
  display_name: string
  scenario: PartitionMode
  count: number
  failure_count: number
  failure_rate: number
  zero_positives: boolean
  wear_summary: WearSummary
}

export interface FactoriesResponse {
  mode: PartitionMode
  partition_hash: string
  split_hash: string
  transform_version: string
  zero_positive_factories: string[]
  factories: FactorySummary[]
}

export interface EvaluationMetrics {
  sample_count: number
  positive_count: number
  negative_count: number
  threshold: number
  tp: number
  fp: number
  tn: number
  fn: number
  precision: number
  recall: number
  f1: number
  accuracy: number
  average_precision: number | null
  undefined_metrics: string[]
  zero_division_convention: string
}

export interface ModelEvaluation {
  split: string
  threshold_policy: string
  metrics: EvaluationMetrics
}

export interface ModelSummary {
  model_id: string
  run_id: string
  factory_id: string | null
  checksum: string
  threshold: number
  transform_version: string
  evaluations: ModelEvaluation[]
}

export interface RunProgress {
  completed_rounds: number
  requested_rounds: number | null
}

export interface RunSummary {
  run_id: string
  group_id: string | null
  method: RunMethod
  mode: PartitionMode | null
  evaluation_split: string
  status: RunStatus
  config: Record<string, unknown>
  split_hash: string | null
  progress: RunProgress
  created_at: string
  started_at: string | null
  ended_at: string | null
  error: string | null
}

export interface RunDetail extends RunSummary {
  models: ModelSummary[]
}

export interface RunListResponse {
  items: RunSummary[]
  total: number
  limit: number
  offset: number
}

export interface RunStartRequest {
  method: RunMethod
  mode?: PartitionMode | null
  rounds?: number | null
  epochs?: number | null
  local_epochs?: number | null
  batch_size?: number | null
  learning_rate?: number | null
  seed: number
  protocol_id?: string | null
}

export interface RunAcceptedResponse {
  run_id: string
  status: RunStatus
  method: RunMethod
  mode: PartitionMode | null
}

export interface ClientRoundEvent {
  factory_id: string
  count: number
  loss: number
  optimizer_steps: number
  elapsed_ms: number
}

export interface RoundMetricsPayload {
  round_no: number
  broadcast_state_sha256: string | null
  previous_aggregate_sha256: string | null
  matches_previous_aggregate: boolean | null
  aggregate_state_sha256: string | null
  selected_threshold: number | null
  validation_metrics_selected: EvaluationMetrics | null
  validation_metrics_fixed_0_5: EvaluationMetrics | null
}

export interface RoundItem {
  round_no: number
  metrics: RoundMetricsPayload
  elapsed_ms: number
  clients: ClientRoundEvent[]
}

export interface RunRoundsResponse {
  run_id: string
  after: number
  rounds: RoundItem[]
}

export interface ComparisonRow {
  group_id: string
  run_id: string
  scenario: string
  method: string
  model_id: string
  factory_id: string | null
  seed: number
  split: string
  threshold_policy: string
  threshold: number
  ap: number | null
  recall: number
  precision: number
  f1: number
  accuracy: number
  tp: number
  fp: number
  tn: number
  fn: number
  sample_count: number
  positive_count: number
  optimizer_steps: number
  elapsed_ms: number
  undefined_metrics: string[]
  checksum: string | null
}

export interface PairedDifference {
  seed: number
  scenario: PartitionMode
  pooled_ap: number | null
  global_ap: number | null
  local_aps: Record<string, number | null>
  mean_local_ap: number | null
  global_minus_pooled_ap: number | null
  global_minus_mean_local_ap: number | null
}

export interface ComparisonResponse {
  group_id: string
  protocol_id: string
  evaluation_split: string
  generated_at_utc: string
  code_revision: string | null
  seeds: number[]
  dataset_sha256: string
  split_hash: string
  partition_hashes: Record<string, string>
  rows: ComparisonRow[]
  paired_differences: PairedDifference[]
  summary_across_seeds: {
    seed_count: number
    variability_note: string
    noniid_minus_iid_global_ap: {
      n: number
      mean: number | null
      sample_std: number | null
    }
  }
  plots: string[]
}

export interface PredictionRequest {
  model_id: string
  air_temperature: number
  process_temperature: number
  rotational_speed: number
  torque: number
  tool_wear: number
}

export interface PredictionResponse {
  model_id: string
  run_id: string
  failure_score: number
  threshold: number
  predicted_failure: boolean
  warnings: string[]
  transform_version: string
  score_note: string
}

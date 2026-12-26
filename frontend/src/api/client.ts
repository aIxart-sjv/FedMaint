import type {
  ComparisonResponse,
  FactoriesResponse,
  HealthResponse,
  PartitionMode,
  PredictionRequest,
  PredictionResponse,
  RunAcceptedResponse,
  RunDetail,
  RunListResponse,
  RunMethod,
  RunRoundsResponse,
  RunStartRequest,
  RunStatus,
} from '../types/api'

export class ApiError extends Error {
  readonly status: number
  readonly detail: string

  constructor(status: number, detail: string) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown }
    if (typeof body.detail === 'string') {
      return body.detail
    }
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) => {
          if (item && typeof item === 'object' && 'msg' in item) {
            return String((item as { msg: unknown }).msg)
          }
          return JSON.stringify(item)
        })
        .join('; ')
    }
    return `HTTP ${response.status}`
  } catch {
    return `HTTP ${response.status}`
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Network error'
    throw new ApiError(0, `Backend unreachable: ${msg}`)
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response)
    throw new ApiError(response.status, detail)
  }
  return (await response.json()) as T
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health', { signal })
}

export function getFactories(mode: PartitionMode, signal?: AbortSignal): Promise<FactoriesResponse> {
  return requestJson<FactoriesResponse>(`/api/factories?mode=${encodeURIComponent(mode)}`, {
    signal,
  })
}

export function patchFactoryName(
  factoryId: string,
  displayName: string,
): Promise<{ id: string; display_name: string }> {
  return requestJson(`/api/factories/${encodeURIComponent(factoryId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ display_name: displayName }),
  })
}

export function startRun(payload: RunStartRequest): Promise<RunAcceptedResponse> {
  return requestJson<RunAcceptedResponse>('/api/runs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function listRuns(
  params: {
    limit?: number
    offset?: number
    method?: RunMethod | ''
    status?: RunStatus | ''
  } = {},
  signal?: AbortSignal,
): Promise<RunListResponse> {
  const qs = new URLSearchParams()
  qs.set('limit', String(params.limit ?? 50))
  qs.set('offset', String(params.offset ?? 0))
  if (params.method) {
    qs.set('method', params.method)
  }
  if (params.status) {
    qs.set('status', params.status)
  }
  return requestJson<RunListResponse>(`/api/runs?${qs.toString()}`, { signal })
}

export function getRun(runId: string, signal?: AbortSignal): Promise<RunDetail> {
  return requestJson<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`, { signal })
}

export function getRunRounds(
  runId: string,
  after = 0,
  signal?: AbortSignal,
): Promise<RunRoundsResponse> {
  return requestJson<RunRoundsResponse>(
    `/api/runs/${encodeURIComponent(runId)}/rounds?after=${encodeURIComponent(String(after))}`,
    { signal },
  )
}

export function getComparison(groupId: string, signal?: AbortSignal): Promise<ComparisonResponse> {
  return requestJson<ComparisonResponse>(`/api/comparisons/${encodeURIComponent(groupId)}`, {
    signal,
  })
}

export function submitPrediction(payload: PredictionRequest): Promise<PredictionResponse> {
  return requestJson<PredictionResponse>('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

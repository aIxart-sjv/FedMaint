import { useEffect, useState } from 'react'
import { ApiError, getFactories, getRun, getRunRounds, listRuns, patchFactoryName } from '../api/client'
import { ScenarioBadge } from '../components/StatusBadge'
import type {
  ClientRoundEvent,
  EvaluationMetrics,
  FactoriesResponse,
  PartitionMode,
} from '../types/api'
import { fmtNum, fmtPct, fmtUtc } from '../utils/format'

interface FactoriesPageProps {
  mode: PartitionMode
  onModeChange: (mode: PartitionMode) => void
}

interface LocalBaselineInfo {
  runId: string
  completedAt: string | null
  split: string
  metrics: EvaluationMetrics
}

interface LastRoundInfo {
  runId: string
  roundNo: number
  event: ClientRoundEvent
}

export function FactoriesPage({ mode, onModeChange }: FactoriesPageProps) {
  const [data, setData] = useState<FactoriesResponse | null>(null)
  const [baselines, setBaselines] = useState<Record<string, LocalBaselineInfo>>({})
  const [lastRounds, setLastRounds] = useState<Record<string, LastRoundInfo>>({})
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [draftNames, setDraftNames] = useState<Record<string, string>>({})
  const [saveMessage, setSaveMessage] = useState<Record<string, { ok: boolean; text: string }>>({})
  const [savingId, setSavingId] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      setLoading(true)
      setError(null)
      setBaselines({})
      setLastRounds({})
      try {
        const resp = await getFactories(mode, controller.signal)
        setData(resp)
        const drafts: Record<string, string> = {}
        for (const f of resp.factories) {
          drafts[f.id] = f.display_name
        }
        setDraftNames(drafts)

        const runs = await listRuns({ limit: 50, status: 'succeeded' }, controller.signal)
        const matchingLocal = runs.items.find((r) => r.method === 'local' && r.mode === mode)
        if (matchingLocal) {
          const detail = await getRun(matchingLocal.run_id, controller.signal)
          const map: Record<string, LocalBaselineInfo> = {}
          for (const model of detail.models) {
            const ev = model.evaluations.find(
              (e) => e.split === 'validation' && e.threshold_policy === 'selected',
            )
            if (model.factory_id && ev) {
              map[model.factory_id] = {
                runId: detail.run_id,
                completedAt: detail.ended_at,
                split: ev.split,
                metrics: ev.metrics,
              }
            }
          }
          setBaselines(map)
        }

        const matchingFed = runs.items.find((r) => r.method === 'fedavg' && r.mode === mode)
        if (matchingFed) {
          const roundsResp = await getRunRounds(matchingFed.run_id, 0, controller.signal)
          const lastRound = roundsResp.rounds[roundsResp.rounds.length - 1]
          if (lastRound) {
            const rmap: Record<string, LastRoundInfo> = {}
            for (const c of lastRound.clients) {
              rmap[c.factory_id] = {
                runId: matchingFed.run_id,
                roundNo: lastRound.round_no,
                event: c,
              }
            }
            setLastRounds(rmap)
          }
        }
      } catch (err) {
        if (controller.signal.aborted) {
          return
        }
        setError(err instanceof ApiError ? err.detail : 'Unable to load factory summaries.')
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }
    void load()
    return () => controller.abort()
  }, [mode])

  async function handleSaveName(factoryId: string) {
    const trimmed = (draftNames[factoryId] ?? '').trim()
    if (trimmed.length < 1 || trimmed.length > 40) {
      setSaveMessage((prev) => ({
        ...prev,
        [factoryId]: { ok: false, text: 'Name must be 1–40 characters.' },
      }))
      return
    }
    setSavingId(factoryId)
    setSaveMessage((prev) => {
      const copy = { ...prev }
      delete copy[factoryId]
      return copy
    })
    try {
      const updated = await patchFactoryName(factoryId, trimmed)
      setData((prev) =>
        prev
          ? {
              ...prev,
              factories: prev.factories.map((f) =>
                f.id === factoryId ? { ...f, display_name: updated.display_name } : f,
              ),
            }
          : prev,
      )
      setDraftNames((prev) => ({ ...prev, [factoryId]: updated.display_name }))
      setSaveMessage((prev) => ({
        ...prev,
        [factoryId]: { ok: true, text: 'Saved display name (membership unchanged).' },
      }))
    } catch (err) {
      setSaveMessage((prev) => ({
        ...prev,
        [factoryId]: {
          ok: false,
          text: err instanceof ApiError ? err.detail : 'Failed to update name.',
        },
      }))
    } finally {
      setSavingId(null)
    }
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-5">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Factories (F1–F4)</h2>
          <p className="mt-1 text-sm text-slate-600">
            Local shard distributions are immutable. Renaming updates display labels only.
          </p>
        </div>
        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1" role="group" aria-label="Partition scenario">
          {(['iid', 'noniid'] as const).map((option) => (
            <button
              key={option}
              type="button"
              aria-pressed={mode === option}
              onClick={() => onModeChange(option)}
              className={`rounded-md px-3 py-1.5 text-xs font-semibold uppercase tracking-wide ${
                mode === option
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {option === 'iid' ? 'IID' : 'Non-IID'}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
          {error}
        </div>
      )}

      {data && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
          <ScenarioBadge mode={data.mode} />
          <span>
            <strong className="text-slate-900">Partition hash:</strong>{' '}
            <code className="font-mono text-[11px]">{data.partition_hash.slice(0, 16)}…</code>
          </span>
          <span>
            <strong className="text-slate-900">Transform:</strong> {data.transform_version}
          </span>
          {data.zero_positive_factories.length > 0 && (
            <span className="rounded border border-amber-300 bg-amber-50 px-2 py-0.5 font-medium text-amber-800">
              Zero-positive clients: {data.zero_positive_factories.join(', ')}
            </span>
          )}
        </div>
      )}

      {loading ? (
        <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-500">
          Loading {mode.toUpperCase()} factory distributions…
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {data?.factories.map((factory) => {
            const baseline = baselines[factory.id]
            const last = lastRounds[factory.id]
            const feedback = saveMessage[factory.id]
            return (
              <article key={factory.id} className="space-y-4 rounded-lg border border-slate-200 bg-white p-5">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-slate-900 px-2 py-0.5 text-xs font-semibold text-white">
                        {factory.id}
                      </span>
                      <h3 className="text-base font-semibold text-slate-900">
                        {factory.display_name}
                      </h3>
                      {factory.zero_positives && (
                        <span className="rounded border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                          Zero failures
                        </span>
                      )}
                    </div>
                  </div>
                  <ScenarioBadge mode={factory.scenario} />
                </div>

                <form
                  className="flex flex-wrap items-center gap-2"
                  onSubmit={(e) => {
                    e.preventDefault()
                    void handleSaveName(factory.id)
                  }}
                >
                  <label htmlFor={`name-${factory.id}`} className="sr-only">
                    Display name for {factory.id}
                  </label>
                  <input
                    id={`name-${factory.id}`}
                    type="text"
                    value={draftNames[factory.id] ?? ''}
                    onChange={(e) =>
                      setDraftNames((prev) => ({ ...prev, [factory.id]: e.target.value }))
                    }
                    maxLength={40}
                    className="min-w-0 flex-1 rounded-md border border-slate-300 px-2.5 py-1.5 text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                  <button
                    type="submit"
                    disabled={savingId === factory.id}
                    className="rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-100 disabled:opacity-50"
                  >
                    {savingId === factory.id ? 'Saving…' : 'Rename'}
                  </button>
                </form>
                {feedback && (
                  <p className={`text-xs ${feedback.ok ? 'text-emerald-700' : 'text-red-700'}`}>
                    {feedback.text}
                  </p>
                )}

                <dl className="grid grid-cols-3 gap-2 rounded-md border border-slate-100 bg-slate-50 p-3 text-xs">
                  <div>
                    <dt className="text-slate-500">Training rows</dt>
                    <dd className="mt-0.5 text-sm font-semibold text-slate-900">{factory.count}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Failures</dt>
                    <dd className="mt-0.5 text-sm font-semibold text-slate-900">
                      {factory.failure_count}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Failure rate</dt>
                    <dd className="mt-0.5 text-sm font-semibold text-slate-900">
                      {fmtPct(factory.failure_rate)}
                    </dd>
                  </div>
                </dl>

                <div className="space-y-1 text-xs">
                  <div className="font-semibold text-slate-700">
                    Tool wear quartiles ({factory.wear_summary.unit})
                  </div>
                  <div className="grid grid-cols-5 gap-1 rounded border border-slate-200 p-2 text-center font-mono text-[11px]">
                    <div>
                      <div className="text-slate-500">min</div>
                      <div className="font-semibold">{factory.wear_summary.min.toFixed(0)}</div>
                    </div>
                    <div>
                      <div className="text-slate-500">p25</div>
                      <div className="font-semibold">{factory.wear_summary.p25.toFixed(0)}</div>
                    </div>
                    <div>
                      <div className="text-slate-500">med</div>
                      <div className="font-semibold">{factory.wear_summary.median.toFixed(0)}</div>
                    </div>
                    <div>
                      <div className="text-slate-500">p75</div>
                      <div className="font-semibold">{factory.wear_summary.p75.toFixed(0)}</div>
                    </div>
                    <div>
                      <div className="text-slate-500">max</div>
                      <div className="font-semibold">{factory.wear_summary.max.toFixed(0)}</div>
                    </div>
                  </div>
                </div>

                <div className="grid gap-2 border-t border-slate-100 pt-3 text-xs sm:grid-cols-2">
                  <div className="rounded border border-teal-200 bg-teal-50/40 p-2.5">
                    <div className="font-semibold text-teal-900">
                      Local Baseline (Validation)
                    </div>
                    {baseline ? (
                      <div className="mt-1 space-y-0.5 text-slate-700">
                        <div>
                          AP: <strong>{fmtNum(baseline.metrics.average_precision)}</strong> · FN:{' '}
                          <strong>{baseline.metrics.fn}</strong>
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {baseline.split} · {fmtUtc(baseline.completedAt)}
                        </div>
                      </div>
                    ) : (
                      <div className="mt-1 text-slate-500">No matching local baseline run.</div>
                    )}
                  </div>
                  <div className="rounded border border-blue-200 bg-blue-50/40 p-2.5">
                    <div className="font-semibold text-blue-900">
                      Last FedAvg Round (Train Loss)
                    </div>
                    {last ? (
                      <div className="mt-1 space-y-0.5 text-slate-700">
                        <div>
                          Round {last.roundNo}: loss{' '}
                          <strong>{fmtNum(last.event.loss)}</strong>
                        </div>
                        <div className="text-[11px] text-slate-500">
                          n={last.event.count} · steps={last.event.optimizer_steps}
                        </div>
                      </div>
                    ) : (
                      <div className="mt-1 text-slate-500">No matching FedAvg round recorded.</div>
                    )}
                  </div>
                </div>
              </article>
            )
          })}
        </div>
      )}
    </div>
  )
}

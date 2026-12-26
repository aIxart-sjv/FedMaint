import { useEffect, useState } from 'react'
import { ApiError, getRun, listRuns } from '../api/client'
import { MethodBadge, ScenarioBadge, StatusBadge } from '../components/StatusBadge'
import type { RunMethod, RunStatus, RunSummary } from '../types/api'
import { downloadTextFile, extractSeed, fmtUtc } from '../utils/format'

interface HistoryPageProps {
  onOpenRun: (runId: string) => void
}

export function HistoryPage({ onOpenRun }: HistoryPageProps) {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [total, setTotal] = useState<number>(0)
  const [methodFilter, setMethodFilter] = useState<RunMethod | ''>('')
  const [statusFilter, setStatusFilter] = useState<RunStatus | ''>('')
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [downloadingId, setDownloadingId] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      setLoading(true)
      setError(null)
      try {
        const resp = await listRuns(
          { limit: 100, method: methodFilter, status: statusFilter },
          controller.signal,
        )
        setRuns(resp.items)
        setTotal(resp.total)
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(err instanceof ApiError ? err.detail : 'Unable to load run history.')
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }
    void load()
    return () => controller.abort()
  }, [methodFilter, statusFilter])

  async function handleDownloadJson(runId: string) {
    setDownloadingId(runId)
    try {
      const detail = await getRun(runId)
      downloadTextFile(`${runId}.json`, JSON.stringify(detail, null, 2), 'application/json')
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : 'Failed to export run JSON.')
    } finally {
      setDownloadingId(null)
    }
  }

  async function handleDownloadCsv(runId: string) {
    setDownloadingId(runId)
    try {
      const detail = await getRun(runId)
      const header =
        'run_id,model_id,factory_id,method,mode,split,threshold_policy,threshold,ap,recall,precision,f1,accuracy,tp,fp,tn,fn\n'
      const lines: string[] = []
      for (const model of detail.models) {
        for (const ev of model.evaluations) {
          const m = ev.metrics
          lines.push(
            [
              detail.run_id,
              model.model_id,
              model.factory_id ?? '',
              detail.method,
              detail.mode ?? '',
              ev.split,
              ev.threshold_policy,
              m.threshold,
              m.average_precision ?? '',
              m.recall,
              m.precision,
              m.f1,
              m.accuracy,
              m.tp,
              m.fp,
              m.tn,
              m.fn,
            ].join(','),
          )
        }
      }
      downloadTextFile(`${runId}_metrics.csv`, header + lines.join('\n') + '\n', 'text/csv')
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : 'Failed to export metrics CSV.')
    } finally {
      setDownloadingId(null)
    }
  }

  return (
    <div className="space-y-5">
      <section className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Run History</h2>
            <p className="mt-1 text-sm text-slate-600">
              Showing {runs.length} of {total} persisted runs (newest first, including failures).
            </p>
          </div>
          <div className="flex flex-wrap gap-3">
            <label className="block text-xs font-medium text-slate-700">
              Method
              <select
                value={methodFilter}
                onChange={(e) => setMethodFilter(e.target.value as RunMethod | '')}
                className="mt-1 block rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
              >
                <option value="">All methods</option>
                <option value="fedavg">FedAvg</option>
                <option value="local">Local</option>
                <option value="centralized">Centralized</option>
                <option value="compare">Compare</option>
              </select>
            </label>
            <label className="block text-xs font-medium text-slate-700">
              Status
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value as RunStatus | '')}
                className="mt-1 block rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
              >
                <option value="">All statuses</option>
                <option value="succeeded">Succeeded</option>
                <option value="failed">Failed</option>
                <option value="running">Running</option>
                <option value="queued">Queued</option>
              </select>
            </label>
          </div>
        </div>
      </section>

      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
          {error}
        </div>
      )}

      <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
        {loading ? (
          <p className="p-6 text-sm text-slate-500">Loading run history…</p>
        ) : runs.length === 0 ? (
          <p className="p-6 text-sm text-slate-500">No runs match the current filters.</p>
        ) : (
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50">
              <tr>
                <th className="px-3 py-2 text-left font-semibold text-slate-700">Run ID</th>
                <th className="px-3 py-2 text-left font-semibold text-slate-700">Method</th>
                <th className="px-3 py-2 text-left font-semibold text-slate-700">Scenario</th>
                <th className="px-3 py-2 text-right font-semibold text-slate-700">Seed</th>
                <th className="px-3 py-2 text-left font-semibold text-slate-700">Split</th>
                <th className="px-3 py-2 text-left font-semibold text-slate-700">Status</th>
                <th className="px-3 py-2 text-left font-semibold text-slate-700">Completed</th>
                <th className="px-3 py-2 text-left font-semibold text-slate-700">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {runs.map((run) => (
                <tr key={run.run_id} className="hover:bg-slate-50">
                  <td className="px-3 py-2 font-mono text-[11px] text-slate-900">
                    <div>{run.run_id}</div>
                    {run.error && (
                      <div className="mt-0.5 max-w-xs truncate font-sans text-[11px] text-red-700">
                        {run.error}
                      </div>
                    )}
                  </td>
                  <td className="px-3 py-2">
                    <MethodBadge method={run.method} />
                  </td>
                  <td className="px-3 py-2">
                    <ScenarioBadge mode={run.mode} />
                  </td>
                  <td className="px-3 py-2 text-right font-mono">{extractSeed(run.config)}</td>
                  <td className="px-3 py-2 text-slate-700">{run.evaluation_split}</td>
                  <td className="px-3 py-2">
                    <StatusBadge status={run.status} />
                  </td>
                  <td className="px-3 py-2 text-slate-600">{fmtUtc(run.ended_at)}</td>
                  <td className="px-3 py-2">
                    <div className="flex flex-wrap gap-1.5">
                      <button
                        type="button"
                        onClick={() => onOpenRun(run.run_id)}
                        className="rounded border border-slate-300 bg-white px-2 py-0.5 font-medium text-slate-800 hover:bg-slate-100"
                      >
                        Open
                      </button>
                      <button
                        type="button"
                        disabled={downloadingId === run.run_id}
                        onClick={() => void handleDownloadJson(run.run_id)}
                        className="rounded border border-slate-300 bg-white px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                      >
                        JSON
                      </button>
                      <button
                        type="button"
                        disabled={downloadingId === run.run_id}
                        onClick={() => void handleDownloadCsv(run.run_id)}
                        className="rounded border border-slate-300 bg-white px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                      >
                        CSV
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}

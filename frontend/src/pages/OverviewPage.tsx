import { useEffect, useState } from 'react'
import { ApiError, getRun, listRuns } from '../api/client'
import { RunContextBar } from '../components/RunContextBar'
import type { HealthResponse, RunDetail } from '../types/api'
import { extractSeed, fmtNum, fmtPct } from '../utils/format'

interface OverviewPageProps {
  health: HealthResponse | null
  healthError: string | null
  onOpenRun: (runId: string) => void
  onNavigateTab: (tab: 'training' | 'factories' | 'comparison' | 'prediction') => void
}

export function OverviewPage({
  health,
  healthError,
  onOpenRun,
  onNavigateTab,
}: OverviewPageProps) {
  const [latestRun, setLatestRun] = useState<RunDetail | null>(null)
  const [totalRuns, setTotalRuns] = useState<number>(0)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      setLoading(true)
      setError(null)
      try {
        const list = await listRuns({ limit: 50, status: 'succeeded' }, controller.signal)
        setTotalRuns(list.total)
        const latestGlobal = list.items.find((item) => item.method === 'fedavg')
        if (!latestGlobal) {
          setLatestRun(null)
          return
        }
        const detail = await getRun(latestGlobal.run_id, controller.signal)
        setLatestRun(detail)
      } catch (err) {
        if (controller.signal.aborted) {
          return
        }
        setError(err instanceof ApiError ? err.detail : 'Unable to load overview metrics.')
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }
    void load()
    return () => controller.abort()
  }, [])

  const model = latestRun?.models[0]
  const selectedEval = model?.evaluations.find(
    (ev) => ev.split === 'validation' && ev.threshold_policy === 'selected',
  )
  const metrics = selectedEval?.metrics

  return (
    <div className="space-y-6">
      <section className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">System Overview</h2>
            <p className="mt-1 text-sm text-slate-600">
              Snapshot predictive maintenance classification across four simulated factories (UCI
              AI4I 2020). Overview metrics display validation-split evaluations only; see the
              frozen Phase 9 archive for the one-time held-out test evaluation.
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs">
            <div className="font-semibold text-slate-700">Backend connectivity</div>
            {healthError ? (
              <div className="mt-0.5 font-semibold text-red-700">Offline: {healthError}</div>
            ) : health ? (
              <div className="mt-0.5 font-semibold text-emerald-700">
                Connected ({health.database} · {health.database_mode})
              </div>
            ) : (
              <div className="mt-0.5 text-slate-500">Checking /api/health…</div>
            )}
          </div>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
        >
          {error}
        </div>
      )}

      {loading ? (
        <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-500">
          Loading latest completed global model…
        </div>
      ) : latestRun && metrics ? (
        <section className="space-y-4 rounded-lg border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Latest Completed Global Model (FedAvg)
              </h3>
              <p className="text-xs text-slate-500">
                {totalRuns} succeeded run{totalRuns === 1 ? '' : 's'} stored in SQLite
              </p>
            </div>
            <button
              type="button"
              onClick={() => onOpenRun(latestRun.run_id)}
              className="rounded-md bg-blue-600 px-3.5 py-1.5 text-sm font-medium text-white hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-1"
            >
              Open run details
            </button>
          </div>

          <RunContextBar
            runId={latestRun.run_id}
            method={latestRun.method}
            scenario={latestRun.mode}
            seed={extractSeed(latestRun.config)}
            split={selectedEval?.split ?? latestRun.evaluation_split}
            status={latestRun.status}
            completedAt={latestRun.ended_at}
          />

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
              <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Average Precision (AP)
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {fmtNum(metrics.average_precision)}
              </div>
              <div className="mt-0.5 text-xs text-slate-500">Primary ranking metric</div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
              <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Failure Recall
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {fmtPct(metrics.recall)}
              </div>
              <div className="mt-0.5 text-xs text-slate-500">
                Threshold {metrics.threshold.toFixed(2)} (TP={metrics.tp})
              </div>
            </div>
            <div className="rounded-lg border border-red-200 bg-red-50/70 p-4">
              <div className="text-xs font-medium uppercase tracking-wide text-red-700">
                Missed Failures (FN)
              </div>
              <div className="mt-1 text-2xl font-bold text-red-900">{metrics.fn}</div>
              <div className="mt-0.5 text-xs text-red-700">
                of {metrics.positive_count} failures · FP={metrics.fp}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
              <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Accuracy
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {fmtPct(metrics.accuracy)}
              </div>
              <div className="mt-0.5 text-xs text-slate-500">
                Always-normal baseline is ~96.60%
              </div>
            </div>
          </div>
        </section>
      ) : (
        <section className="rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center">
          <h3 className="text-base font-semibold text-slate-900">
            No completed global FedAvg model yet
          </h3>
          <p className="mx-auto mt-1 max-w-md text-sm text-slate-600">
            Launch a 2-round federated training smoke run to verify client aggregation, live round
            progress, and validation scoring.
          </p>
          <button
            type="button"
            onClick={() => onNavigateTab('training')}
            className="mt-4 rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            Start first training run
          </button>
        </section>
      )}

      <section className="grid gap-3 sm:grid-cols-3">
        <button
          type="button"
          onClick={() => onNavigateTab('factories')}
          className="rounded-lg border border-slate-200 bg-white p-4 text-left hover:border-blue-300 hover:bg-blue-50/30"
        >
          <div className="text-sm font-semibold text-slate-900">Inspect Factories</div>
          <p className="mt-1 text-xs text-slate-600">
            Compare IID vs non-IID tool-wear quartiles, failure rates, and rename F1–F4.
          </p>
        </button>
        <button
          type="button"
          onClick={() => onNavigateTab('comparison')}
          className="rounded-lg border border-slate-200 bg-white p-4 text-left hover:border-blue-300 hover:bg-blue-50/30"
        >
          <div className="text-sm font-semibold text-slate-900">Compare Studies</div>
          <p className="mt-1 text-xs text-slate-600">
            View paired AP, recall, confusion matrices, and thresholds across methods.
          </p>
        </button>
        <button
          type="button"
          onClick={() => onNavigateTab('prediction')}
          className="rounded-lg border border-slate-200 bg-white p-4 text-left hover:border-blue-300 hover:bg-blue-50/30"
        >
          <div className="text-sm font-semibold text-slate-900">Score a Reading</div>
          <p className="mt-1 text-xs text-slate-600">
            Submit five physical sensor values to a completed model and inspect warnings.
          </p>
        </button>
      </section>
    </div>
  )
}

import { useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ApiError, startRun } from '../api/client'
import { RunContextBar } from '../components/RunContextBar'
import { useRunPolling } from '../hooks/useRunPolling'
import type { PartitionMode, RunMethod, RunStartRequest } from '../types/api'
import { extractSeed, fmtNum, fmtPct } from '../utils/format'

interface TrainingPageProps {
  selectedRunId: string | null
  onSelectRun: (runId: string) => void
}

export function TrainingPage({ selectedRunId, onSelectRun }: TrainingPageProps) {
  const [method, setMethod] = useState<RunMethod>('fedavg')
  const [mode, setMode] = useState<PartitionMode>('iid')
  const [rounds, setRounds] = useState<number>(2)
  const [epochs, setEpochs] = useState<number>(2)
  const [localEpochs, setLocalEpochs] = useState<number>(1)
  const [batchSize, setBatchSize] = useState<number>(64)
  const [learningRate, setLearningRate] = useState<number>(0.001)
  const [seed, setSeed] = useState<number>(11)
  const [protocolId, setProtocolId] = useState<string>('smoke-2r-v1')
  const [submitting, setSubmitting] = useState<boolean>(false)
  const [submitError, setSubmitError] = useState<string | null>(null)

  const { run, rounds: roundItems, loading, error: pollError, polling } =
    useRunPolling(selectedRunId)

  const isActive = run?.status === 'queued' || run?.status === 'running'

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (submitting || isActive) {
      return
    }
    setSubmitting(true)
    setSubmitError(null)
    let payload: RunStartRequest
    if (method === 'fedavg') {
      payload = {
        method: 'fedavg',
        mode,
        rounds,
        local_epochs: localEpochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        seed,
      }
    } else if (method === 'local') {
      payload = {
        method: 'local',
        mode,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        seed,
      }
    } else if (method === 'centralized') {
      payload = {
        method: 'centralized',
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        seed,
      }
    } else {
      payload = {
        method: 'compare',
        protocol_id: protocolId,
        seed,
      }
    }

    try {
      const accepted = await startRun(payload)
      onSelectRun(accepted.run_id)
    } catch (err) {
      setSubmitError(err instanceof ApiError ? err.detail : 'Failed to start training job.')
    } finally {
      setSubmitting(false)
    }
  }

  const chartData = roundItems.map((item) => {
    const sel = item.metrics.validation_metrics_selected
    const losses = item.clients.map((c) => c.loss)
    const meanLoss =
      losses.length > 0 ? losses.reduce((acc, v) => acc + v, 0) / losses.length : null
    return {
      round_no: item.round_no,
      ap: sel ? sel.average_precision : null,
      f1: sel ? sel.f1 : null,
      recall: sel ? sel.recall : null,
      fn: sel ? sel.fn : null,
      mean_train_loss: meanLoss,
      threshold: sel ? sel.threshold : null,
    }
  })

  const budgetLabel =
    method === 'fedavg'
      ? `${rounds} round${rounds === 1 ? '' : 's'} × ${localEpochs} local epoch${localEpochs === 1 ? '' : 's'} per factory (4 factories)`
      : method === 'local'
        ? `${epochs} epoch${epochs === 1 ? '' : 's'} per factory (4 independent models)`
        : method === 'centralized'
          ? `${epochs} epoch${epochs === 1 ? '' : 's'} on pooled training shards (7,000 rows)`
          : `Registered protocol ${protocolId} for seed ${seed} (validation only)`

  return (
    <div className="space-y-6">
      <section className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="text-lg font-semibold text-slate-900">Launch Training Run</h2>
        <p className="mt-1 text-sm text-slate-600">
          Defaults match the experiment plan (CPU float32, Adam lr=0.001 reset each round boundary,
          batch size=64, pos_weight=10.0). Use 2 rounds for smoke tests.
        </p>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-4">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="block text-xs font-medium text-slate-700">
              Method
              <select
                value={method}
                onChange={(e) => setMethod(e.target.value as RunMethod)}
                className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
              >
                <option value="fedavg">FedAvg (Flower)</option>
                <option value="local">Local (F1–F4 independent)</option>
                <option value="centralized">Centralized (pooled)</option>
                <option value="compare">Compare (protocol)</option>
              </select>
            </label>

            {(method === 'fedavg' || method === 'local') && (
              <label className="block text-xs font-medium text-slate-700">
                Scenario
                <select
                  value={mode}
                  onChange={(e) => setMode(e.target.value as PartitionMode)}
                  className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
                >
                  <option value="iid">IID</option>
                  <option value="noniid">Non-IID (tool wear skew)</option>
                </select>
              </label>
            )}

            {method === 'compare' && (
              <label className="block text-xs font-medium text-slate-700">
                Registered protocol
                <select
                  value={protocolId}
                  onChange={(e) => setProtocolId(e.target.value)}
                  className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
                >
                  <option value="smoke-2r-v1">smoke-2r-v1 (2 rounds)</option>
                  <option value="main-v1">main-v1 (20 rounds)</option>
                </select>
              </label>
            )}

            {method === 'fedavg' && (
              <>
                <label className="block text-xs font-medium text-slate-700">
                  Rounds (1–100)
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={rounds}
                    onChange={(e) => setRounds(Number(e.target.value))}
                    className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-2 text-sm text-slate-900"
                  />
                </label>
                <label className="block text-xs font-medium text-slate-700">
                  Local epochs (1–10)
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={localEpochs}
                    onChange={(e) => setLocalEpochs(Number(e.target.value))}
                    className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-2 text-sm text-slate-900"
                  />
                </label>
              </>
            )}

            {(method === 'local' || method === 'centralized') && (
              <label className="block text-xs font-medium text-slate-700">
                Epochs (1–100)
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-2 text-sm text-slate-900"
                />
              </label>
            )}

            <label className="block text-xs font-medium text-slate-700">
              Seed
              <input
                type="number"
                min={0}
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-2 text-sm text-slate-900"
              />
            </label>

            {method !== 'compare' && (
              <>
                <label className="block text-xs font-medium text-slate-700">
                  Batch size (8–512)
                  <input
                    type="number"
                    min={8}
                    max={512}
                    value={batchSize}
                    onChange={(e) => setBatchSize(Number(e.target.value))}
                    className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-2 text-sm text-slate-900"
                  />
                </label>
                <label className="block text-xs font-medium text-slate-700">
                  Learning rate (0, 0.1]
                  <input
                    type="number"
                    step="0.0001"
                    min={0.00001}
                    max={0.1}
                    value={learningRate}
                    onChange={(e) => setLearningRate(Number(e.target.value))}
                    className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-2 text-sm text-slate-900"
                  />
                </label>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
            <span>
              <strong className="text-slate-900">Training budget:</strong> {budgetLabel}
            </span>
            <button
              type="submit"
              disabled={submitting || isActive}
              className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-400"
            >
              {submitting ? 'Submitting…' : isActive ? 'Worker busy…' : 'Start Run'}
            </button>
          </div>
          {submitError && (
            <div role="alert" className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
              {submitError}
            </div>
          )}
        </form>
      </section>

      {selectedRunId && (
        <section className="space-y-4 rounded-lg border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-slate-900">Selected Run Monitor</h3>
            {polling && (
              <span className="text-xs font-medium text-amber-800">
                Polling every 2 seconds…
              </span>
            )}
          </div>

          {pollError && (
            <div role="alert" className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
              Connection issue: {pollError}
            </div>
          )}

          {loading && !run && <p className="text-sm text-slate-500">Loading run details…</p>}

          {run && (
            <>
              <RunContextBar
                runId={run.run_id}
                method={run.method}
                scenario={run.mode}
                seed={extractSeed(run.config)}
                split={run.evaluation_split}
                status={run.status}
                completedAt={run.ended_at}
              />

              {run.error && (
                <div role="alert" className="rounded-md border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-800">
                  <strong>Failure details:</strong> {run.error}
                </div>
              )}

              {run.progress.requested_rounds !== null && (
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs font-medium text-slate-700">
                    <span>Round progress</span>
                    <span>
                      {roundItems.length || run.progress.completed_rounds} /{' '}
                      {run.progress.requested_rounds} completed rounds
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                    <div
                      className="h-full bg-blue-600 transition-all"
                      style={{
                        width: `${Math.min(
                          100,
                          ((roundItems.length || run.progress.completed_rounds) /
                            Math.max(1, run.progress.requested_rounds)) *
                            100,
                        )}%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {chartData.length > 0 && (
                <div className="space-y-4">
                  <div className="grid gap-4 lg:grid-cols-2">
                    <div className="rounded-lg border border-slate-200 p-4">
                      <h4 className="mb-2 text-sm font-semibold text-slate-900">
                        Global Validation Curves ({run.evaluation_split})
                      </h4>
                      <div className="h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={chartData} margin={{ bottom: 18, right: 8 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis
                              dataKey="round_no"
                              label={{ value: 'Round', position: 'insideBottom', offset: -10 }}
                            />
                            <YAxis domain={[0, 1]} />
                            <Tooltip />
                            <Legend verticalAlign="top" height={28} />
                            <Line
                              type="monotone"
                              dataKey="ap"
                              name="AP"
                              stroke="#2563eb"
                              strokeWidth={2}
                              isAnimationActive={false}
                              connectNulls={false}
                              dot={{ r: 3 }}
                            />
                            <Line
                              type="monotone"
                              dataKey="f1"
                              name="F1 (selected)"
                              stroke="#0d9488"
                              strokeWidth={2}
                              isAnimationActive={false}
                              connectNulls={false}
                              dot={{ r: 3 }}
                            />
                            <Line
                              type="monotone"
                              dataKey="recall"
                              name="Recall"
                              stroke="#d97706"
                              strokeWidth={1.75}
                              isAnimationActive={false}
                              connectNulls={false}
                              dot={{ r: 2.5 }}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-200 p-4">
                      <h4 className="mb-2 text-sm font-semibold text-slate-900">
                        Mean Client Training Loss (per round)
                      </h4>
                      <div className="h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={chartData} margin={{ bottom: 18, right: 8 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis
                              dataKey="round_no"
                              label={{ value: 'Round', position: 'insideBottom', offset: -10 }}
                            />
                            <YAxis />
                            <Tooltip />
                            <Legend verticalAlign="top" height={28} />
                            <Line
                              type="monotone"
                              dataKey="mean_train_loss"
                              name="Mean client train loss"
                              stroke="#0f172a"
                              strokeWidth={2}
                              isAnimationActive={false}
                              connectNulls={false}
                              dot={{ r: 3 }}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>

                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="min-w-full divide-y divide-slate-200 text-xs">
                      <thead className="bg-slate-50">
                        <tr>
                          <th className="px-3 py-2 text-left font-semibold text-slate-700">Round</th>
                          <th className="px-3 py-2 text-right font-semibold text-slate-700">AP</th>
                          <th className="px-3 py-2 text-right font-semibold text-slate-700">Threshold</th>
                          <th className="px-3 py-2 text-right font-semibold text-slate-700">Recall</th>
                          <th className="px-3 py-2 text-right font-semibold text-slate-700">F1</th>
                          <th className="px-3 py-2 text-right font-semibold text-slate-700">FN</th>
                          <th className="px-3 py-2 text-right font-semibold text-slate-700">Mean Train Loss</th>
                          <th className="px-3 py-2 text-left font-semibold text-slate-700">Continuity</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white font-mono">
                        {roundItems.map((item) => {
                          const sel = item.metrics.validation_metrics_selected
                          const losses = item.clients.map((c) => c.loss)
                          const meanLoss =
                            losses.length > 0
                              ? losses.reduce((a, b) => a + b, 0) / losses.length
                              : null
                          return (
                            <tr key={item.round_no}>
                              <td className="px-3 py-1.5 text-slate-900">{item.round_no}</td>
                              <td className="px-3 py-1.5 text-right">{fmtNum(sel?.average_precision)}</td>
                              <td className="px-3 py-1.5 text-right">{fmtNum(sel?.threshold, 2)}</td>
                              <td className="px-3 py-1.5 text-right">{fmtPct(sel?.recall)}</td>
                              <td className="px-3 py-1.5 text-right">{fmtNum(sel?.f1)}</td>
                              <td className="px-3 py-1.5 text-right text-red-700">{sel?.fn ?? '—'}</td>
                              <td className="px-3 py-1.5 text-right">{fmtNum(meanLoss)}</td>
                              <td className="px-3 py-1.5 text-left font-sans text-slate-600">
                                {item.metrics.matches_previous_aggregate === null
                                  ? 'init'
                                  : item.metrics.matches_previous_aggregate
                                    ? 'Verified'
                                    : 'Mismatch'}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {run.models.length > 0 && run.method !== 'fedavg' && (
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead className="bg-slate-50">
                      <tr>
                        <th className="px-3 py-2 text-left font-semibold text-slate-700">Model ID</th>
                        <th className="px-3 py-2 text-left font-semibold text-slate-700">Factory</th>
                        <th className="px-3 py-2 text-right font-semibold text-slate-700">AP</th>
                        <th className="px-3 py-2 text-right font-semibold text-slate-700">Threshold</th>
                        <th className="px-3 py-2 text-right font-semibold text-slate-700">Recall</th>
                        <th className="px-3 py-2 text-right font-semibold text-slate-700">F1</th>
                        <th className="px-3 py-2 text-right font-semibold text-slate-700">FN / FP</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white font-mono">
                      {run.models.map((model) => {
                        const sel = model.evaluations.find(
                          (e) => e.split === 'validation' && e.threshold_policy === 'selected',
                        )?.metrics
                        return (
                          <tr key={model.model_id}>
                            <td className="px-3 py-2 text-slate-900">{model.model_id}</td>
                            <td className="px-3 py-2 font-sans">{model.factory_id ?? 'Pooled'}</td>
                            <td className="px-3 py-2 text-right">{fmtNum(sel?.average_precision)}</td>
                            <td className="px-3 py-2 text-right">{fmtNum(sel?.threshold, 2)}</td>
                            <td className="px-3 py-2 text-right">{fmtPct(sel?.recall)}</td>
                            <td className="px-3 py-2 text-right">{fmtNum(sel?.f1)}</td>
                            <td className="px-3 py-2 text-right">
                              {sel ? `${sel.fn} / ${sel.fp}` : '—'}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </section>
      )}
    </div>
  )
}

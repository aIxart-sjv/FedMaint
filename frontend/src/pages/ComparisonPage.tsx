import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ApiError, getComparison, listRuns } from '../api/client'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { MethodBadge, ScenarioBadge } from '../components/StatusBadge'
import type { ComparisonResponse, ComparisonRow } from '../types/api'
import { fmtNum, fmtPct, fmtUtc } from '../utils/format'

interface ComparisonPageProps {
  selectedGroupId: string | null
  onSelectGroup: (groupId: string) => void
}

export function ComparisonPage({ selectedGroupId, onSelectGroup }: ComparisonPageProps) {
  const [groupIds, setGroupIds] = useState<string[]>([])
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null)
  const [policyFilter, setPolicyFilter] = useState<'selected' | 'fixed_0_5'>('selected')
  const [matrixKey, setMatrixKey] = useState<string>('')
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    async function loadGroups() {
      try {
        const runs = await listRuns({ limit: 200 }, controller.signal)
        const seen = new Set<string>()
        const ids: string[] = []
        for (const item of runs.items) {
          if (item.group_id && !seen.has(item.group_id)) {
            seen.add(item.group_id)
            ids.push(item.group_id)
          }
        }
        setGroupIds(ids)
        if (!selectedGroupId && ids.length > 0) {
          onSelectGroup(ids[0])
        }
        if (ids.length === 0) {
          setLoading(false)
        }
      } catch (err) {
        if (controller.signal.aborted) {
          return
        }
        setError(err instanceof ApiError ? err.detail : 'Unable to discover comparison groups.')
        setLoading(false)
      }
    }
    void loadGroups()
    return () => controller.abort()
  }, [selectedGroupId, onSelectGroup])

  useEffect(() => {
    if (!selectedGroupId) {
      return
    }
    const groupId = selectedGroupId
    const controller = new AbortController()
    async function loadGroup() {
      setLoading(true)
      setError(null)
      try {
        const data = await getComparison(groupId, controller.signal)
        setComparison(data)
        const firstRow = data.rows.find(
          (r) => r.threshold_policy === 'selected' && r.method === 'fedavg',
        )
        if (firstRow) {
          setMatrixKey(`${firstRow.scenario}:${firstRow.model_id}:${firstRow.threshold_policy}`)
        }
      } catch (err) {
        if (controller.signal.aborted) {
          return
        }
        setComparison(null)
        setError(err instanceof ApiError ? err.detail : 'Unable to load comparison.')
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }
    void loadGroup()
    return () => controller.abort()
  }, [selectedGroupId])

  const visibleComparison = selectedGroupId ? comparison : null
  const visibleRows: ComparisonRow[] = visibleComparison
    ? visibleComparison.rows.filter(
        (r) => r.threshold_policy === policyFilter || r.threshold_policy === 'always_normal',
      )
    : []

  const barData = visibleRows.map((row) => ({
    label:
      row.method === 'always_normal'
        ? `Always normal (${row.scenario})`
        : row.method === 'centralized'
          ? 'Centralized'
          : row.method === 'fedavg'
            ? `FedAvg (${row.scenario})`
            : `Local ${row.factory_id} (${row.scenario})`,
    ap: row.ap,
    recall: row.recall,
  }))

  const activeMatrixRow = visibleRows.find(
    (r) => `${r.scenario}:${r.model_id}:${r.threshold_policy}` === matrixKey,
  ) ?? visibleRows[0]

  return (
    <div className="space-y-5">
      <section className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Study Comparison</h2>
            <p className="mt-1 text-sm text-slate-600">
              Only compatible runs sharing identical dataset SHA-256, split hash, and seed
              initialization are grouped together.
            </p>
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <label className="block text-xs font-medium text-slate-700">
              Comparison group
              <select
                value={selectedGroupId ?? ''}
                onChange={(e) => onSelectGroup(e.target.value)}
                disabled={groupIds.length === 0}
                className="mt-1 block rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900"
              >
                {groupIds.length === 0 && <option value="">No comparison groups yet</option>}
                {groupIds.map((gid) => (
                  <option key={gid} value={gid}>
                    {gid}
                  </option>
                ))}
              </select>
            </label>
            <label className="block text-xs font-medium text-slate-700">
              Threshold policy
              <select
                value={policyFilter}
                onChange={(e) => setPolicyFilter(e.target.value as 'selected' | 'fixed_0_5')}
                className="mt-1 block rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900"
              >
                <option value="selected">Validation-selected (best F1)</option>
                <option value="fixed_0_5">Fixed threshold (0.50)</option>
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

      {loading ? (
        <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-500">
          Loading comparison results…
        </div>
      ) : !comparison ? (
        <div className="rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-600">
          No comparison group available. Run a comparison from the Training tab or CLI (`compare`).
        </div>
      ) : (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
            <span>
              <strong className="text-slate-900">Protocol:</strong> {comparison.protocol_id}
            </span>
            <span>
              <strong className="text-slate-900">Evaluation split:</strong>{' '}
              {comparison.evaluation_split}
            </span>
            <span>
              <strong className="text-slate-900">Seeds:</strong> [{comparison.seeds.join(', ')}]
            </span>
            <span>
              <strong className="text-slate-900">Split hash:</strong>{' '}
              <code className="font-mono text-[11px]">{comparison.split_hash.slice(0, 14)}…</code>
            </span>
            <span>
              <strong className="text-slate-900">Completed:</strong>{' '}
              {fmtUtc(comparison.generated_at_utc)}
            </span>
          </div>

          <section className="rounded-lg border border-slate-200 bg-white p-5">
            <h3 className="mb-3 text-sm font-semibold text-slate-900">
              Average Precision (AP) & Failure Recall ({comparison.evaluation_split} split ·{' '}
              {policyFilter})
            </h3>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={barData} margin={{ bottom: 52, left: 4, right: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="label"
                    angle={-28}
                    textAnchor="end"
                    interval={0}
                    height={68}
                    tick={{ fontSize: 10 }}
                  />
                  <YAxis domain={[0, 1]} />
                  <Tooltip />
                  <Legend verticalAlign="top" />
                  <Bar
                    dataKey="ap"
                    name="Average Precision (AP)"
                    fill="#2563eb"
                    isAnimationActive={false}
                  />
                  <Bar
                    dataKey="recall"
                    name="Failure Recall"
                    fill="#d97706"
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="rounded-lg border border-slate-200 bg-white p-5">
            <h3 className="mb-3 text-sm font-semibold text-slate-900">Exact Metrics Table</h3>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold text-slate-700">Scenario</th>
                    <th className="px-3 py-2 text-left font-semibold text-slate-700">Method</th>
                    <th className="px-3 py-2 text-left font-semibold text-slate-700">Factory</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">Seed</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">AP</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">Thr</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">Recall</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">Precision</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">F1</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">Acc</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">FN</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-700">FP</th>
                    <th className="px-3 py-2 text-left font-semibold text-slate-700">Matrix</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white font-mono">
                  {visibleRows.map((row) => {
                    const key = `${row.scenario}:${row.model_id}:${row.threshold_policy}`
                    return (
                      <tr key={key} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans">
                          <ScenarioBadge mode={row.scenario} />
                        </td>
                        <td className="px-3 py-2 font-sans">
                          <MethodBadge method={row.method} />
                        </td>
                        <td className="px-3 py-2 font-sans text-slate-700">
                          {row.factory_id ?? '—'}
                        </td>
                        <td className="px-3 py-2 text-right">{row.seed}</td>
                        <td className="px-3 py-2 text-right font-semibold">{fmtNum(row.ap)}</td>
                        <td className="px-3 py-2 text-right">{row.threshold.toFixed(2)}</td>
                        <td className="px-3 py-2 text-right">{fmtPct(row.recall)}</td>
                        <td className="px-3 py-2 text-right">{fmtPct(row.precision)}</td>
                        <td className="px-3 py-2 text-right">{fmtNum(row.f1)}</td>
                        <td className="px-3 py-2 text-right">{fmtPct(row.accuracy)}</td>
                        <td className="px-3 py-2 text-right text-red-700">{row.fn}</td>
                        <td className="px-3 py-2 text-right text-amber-800">{row.fp}</td>
                        <td className="px-3 py-2 font-sans">
                          <button
                            type="button"
                            onClick={() => setMatrixKey(key)}
                            className="rounded border border-slate-300 px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {activeMatrixRow && (
            <ConfusionMatrix
              title={`${activeMatrixRow.method} (${activeMatrixRow.scenario}${
                activeMatrixRow.factory_id ? ` · ${activeMatrixRow.factory_id}` : ''
              }, seed ${activeMatrixRow.seed}, ${activeMatrixRow.split})`}
              tp={activeMatrixRow.tp}
              fp={activeMatrixRow.fp}
              tn={activeMatrixRow.tn}
              fn={activeMatrixRow.fn}
              threshold={activeMatrixRow.threshold}
            />
          )}

          <p className="text-xs text-slate-500">
            {comparison.summary_across_seeds.variability_note}
          </p>
        </div>
      )}
    </div>
  )
}

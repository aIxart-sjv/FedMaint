import { fmtUtc } from '../utils/format'
import { MethodBadge, ScenarioBadge, StatusBadge } from './StatusBadge'
import type { RunStatus } from '../types/api'

interface RunContextBarProps {
  runId: string
  method?: string
  scenario: string | null
  seed: string
  split: string
  status?: RunStatus
  completedAt: string | null
}

export function RunContextBar({
  runId,
  method,
  scenario,
  seed,
  split,
  status,
  completedAt,
}: RunContextBarProps) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
      <div className="flex items-center gap-2">
        <span className="font-semibold text-slate-900">Run</span>
        <code className="rounded bg-white px-1.5 py-0.5 font-mono text-[11px] text-slate-800 border border-slate-200">
          {runId}
        </code>
      </div>
      {method && <MethodBadge method={method} />}
      <ScenarioBadge mode={scenario} />
      {status && <StatusBadge status={status} />}
      <span>
        <strong className="text-slate-900">Seed:</strong> {seed}
      </span>
      <span>
        <strong className="text-slate-900">Split:</strong> {split}
      </span>
      <span>
        <strong className="text-slate-900">Completed:</strong> {fmtUtc(completedAt)}
      </span>
    </div>
  )
}

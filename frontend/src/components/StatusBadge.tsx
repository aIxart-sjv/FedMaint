import type { PartitionMode, RunMethod, RunStatus } from '../types/api'

const STATUS_STYLES: Record<RunStatus, string> = {
  queued: 'bg-slate-100 text-slate-700 border-slate-300',
  running: 'bg-amber-50 text-amber-800 border-amber-300',
  succeeded: 'bg-emerald-50 text-emerald-800 border-emerald-300',
  failed: 'bg-red-50 text-red-800 border-red-300',
}

export function StatusBadge({ status }: { status: RunStatus }) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide ${STATUS_STYLES[status]}`}
    >
      {status}
    </span>
  )
}

const METHOD_META: Record<string, { label: string; style: string }> = {
  fedavg: { label: 'FedAvg', style: 'bg-blue-50 text-blue-800 border-blue-200' },
  centralized: { label: 'Centralized', style: 'bg-slate-900 text-white border-slate-900' },
  local: { label: 'Local', style: 'bg-teal-50 text-teal-800 border-teal-200' },
  compare: { label: 'Compare', style: 'bg-indigo-50 text-indigo-800 border-indigo-200' },
  always_normal: {
    label: 'Always normal',
    style: 'bg-slate-100 text-slate-700 border-slate-300',
  },
}

export function MethodBadge({ method }: { method: RunMethod | string }) {
  const meta = METHOD_META[method] ?? {
    label: method,
    style: 'bg-slate-100 text-slate-700 border-slate-300',
  }
  return (
    <span
      className={`inline-flex items-center rounded border px-2 py-0.5 text-xs font-medium ${meta.style}`}
    >
      {meta.label}
    </span>
  )
}

export function ScenarioBadge({ mode }: { mode: PartitionMode | string | null }) {
  if (!mode) {
    return (
      <span className="inline-flex items-center rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs font-medium text-slate-600">
        Pooled / N/A
      </span>
    )
  }
  if (mode === 'iid') {
    return (
      <span className="inline-flex items-center rounded border border-blue-200 bg-blue-50 px-2 py-0.5 text-xs font-medium text-blue-800">
        IID
      </span>
    )
  }
  if (mode === 'noniid') {
    return (
      <span className="inline-flex items-center rounded border border-amber-300 bg-amber-50 px-2 py-0.5 text-xs font-medium text-amber-800">
        Non-IID
      </span>
    )
  }
  return (
    <span className="inline-flex items-center rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs font-medium text-slate-700">
      {mode}
    </span>
  )
}

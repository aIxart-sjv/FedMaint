import { useCallback, useEffect, useState } from 'react'
import { ApiError, getHealth } from './api/client'
import { ComparisonPage } from './pages/ComparisonPage'
import { FactoriesPage } from './pages/FactoriesPage'
import { HistoryPage } from './pages/HistoryPage'
import { OverviewPage } from './pages/OverviewPage'
import { PredictionPage } from './pages/PredictionPage'
import { TrainingPage } from './pages/TrainingPage'
import type { HealthResponse, PartitionMode } from './types/api'

type TabId = 'overview' | 'factories' | 'training' | 'comparison' | 'prediction' | 'history'

const TABS: Array<{ id: TabId; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'factories', label: 'Factories' },
  { id: 'training', label: 'Training' },
  { id: 'comparison', label: 'Comparison' },
  { id: 'prediction', label: 'Prediction' },
  { id: 'history', label: 'History' },
]

interface UrlState {
  tab: TabId
  runId: string | null
  groupId: string | null
  mode: PartitionMode
}

function parseUrlState(): UrlState {
  const params = new URLSearchParams(window.location.search)
  const rawTab = params.get('tab')
  const tab: TabId = TABS.some((t) => t.id === rawTab) ? (rawTab as TabId) : 'overview'
  const rawMode = params.get('mode')
  const mode: PartitionMode = rawMode === 'noniid' ? 'noniid' : 'iid'
  return {
    tab,
    runId: params.get('run'),
    groupId: params.get('group'),
    mode,
  }
}

function writeUrlState(state: UrlState): void {
  const params = new URLSearchParams()
  if (state.tab !== 'overview') {
    params.set('tab', state.tab)
  }
  if (state.runId) {
    params.set('run', state.runId)
  }
  if (state.groupId) {
    params.set('group', state.groupId)
  }
  if (state.mode !== 'iid') {
    params.set('mode', state.mode)
  }
  const qs = params.toString()
  const nextUrl = qs ? `${window.location.pathname}?${qs}` : window.location.pathname
  window.history.pushState(null, '', nextUrl)
}

function App() {
  const [urlState, setUrlState] = useState<UrlState>(() => parseUrlState())
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)

  const updateUrl = useCallback((patch: Partial<UrlState>) => {
    setUrlState((prev) => {
      const next: UrlState = { ...prev, ...patch }
      writeUrlState(next)
      return next
    })
  }, [])

  useEffect(() => {
    function handlePopState() {
      setUrlState(parseUrlState())
    }
    window.addEventListener('popstate', handlePopState)
    return () => window.removeEventListener('popstate', handlePopState)
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function pollHealth() {
      try {
        const resp = await getHealth(controller.signal)
        if (active) {
          setHealth(resp)
          setHealthError(null)
        }
      } catch (err) {
        if (!active || controller.signal.aborted) {
          return
        }
        setHealth(null)
        setHealthError(err instanceof ApiError ? err.detail : 'Backend unreachable')
      }
    }

    void pollHealth()
    const interval = window.setInterval(() => {
      void pollHealth()
    }, 10000)

    return () => {
      active = false
      controller.abort()
      window.clearInterval(interval)
    }
  }, [])

  function handleTabKeyDown(e: React.KeyboardEvent, index: number) {
    if (e.key === 'ArrowRight') {
      e.preventDefault()
      const next = TABS[(index + 1) % TABS.length]
      updateUrl({ tab: next.id })
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault()
      const prev = TABS[(index - 1 + TABS.length) % TABS.length]
      updateUrl({ tab: prev.id })
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">FedMaint</h1>
            <p className="text-xs text-slate-600">
              Federated Predictive Maintenance · UCI AI4I 2020 (Validation-Only Dashboard)
            </p>
          </div>
          <div
            aria-live="polite"
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold ${
              healthError
                ? 'border-red-300 bg-red-50 text-red-800'
                : health
                  ? 'border-emerald-300 bg-emerald-50 text-emerald-800'
                  : 'border-slate-300 bg-slate-100 text-slate-600'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                healthError ? 'bg-red-600' : health ? 'bg-emerald-600' : 'bg-slate-400'
              }`}
              aria-hidden="true"
            />
            {healthError ? 'API Offline' : health ? `API Online (${health.database})` : 'Connecting…'}
          </div>
        </div>

        <nav
          className="mx-auto max-w-7xl overflow-x-auto px-4 sm:px-6"
          aria-label="Dashboard sections"
        >
          <div role="tablist" className="flex gap-1 border-t border-slate-100">
            {TABS.map((tab, index) => {
              const selected = urlState.tab === tab.id
              return (
                <button
                  key={tab.id}
                  id={`tab-${tab.id}`}
                  role="tab"
                  type="button"
                  aria-selected={selected}
                  aria-controls={`panel-${tab.id}`}
                  tabIndex={selected ? 0 : -1}
                  onKeyDown={(e) => handleTabKeyDown(e, index)}
                  onClick={() => updateUrl({ tab: tab.id })}
                  className={`whitespace-nowrap border-b-2 px-4 py-2.5 text-sm font-medium focus:outline-none focus:ring-2 focus:ring-inset focus:ring-blue-500 ${
                    selected
                      ? 'border-blue-600 text-blue-700'
                      : 'border-transparent text-slate-600 hover:border-slate-300 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              )
            })}
          </div>
        </nav>
      </header>

      <main
        id={`panel-${urlState.tab}`}
        role="tabpanel"
        aria-labelledby={`tab-${urlState.tab}`}
        className="mx-auto max-w-7xl px-4 py-6 sm:px-6"
      >
        {healthError && (
          <div
            role="alert"
            className="mb-5 rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800"
          >
            <strong>Backend disconnected:</strong> {healthError}. Data shown below may be stale
            until reconnection succeeds.
          </div>
        )}

        {urlState.tab === 'overview' && (
          <OverviewPage
            health={health}
            healthError={healthError}
            onOpenRun={(runId) => updateUrl({ tab: 'training', runId })}
            onNavigateTab={(tab) => updateUrl({ tab })}
          />
        )}
        {urlState.tab === 'factories' && (
          <FactoriesPage
            mode={urlState.mode}
            onModeChange={(mode) => updateUrl({ mode })}
          />
        )}
        {urlState.tab === 'training' && (
          <TrainingPage
            selectedRunId={urlState.runId}
            onSelectRun={(runId) => updateUrl({ runId })}
          />
        )}
        {urlState.tab === 'comparison' && (
          <ComparisonPage
            selectedGroupId={urlState.groupId}
            onSelectGroup={(groupId) => updateUrl({ groupId })}
          />
        )}
        {urlState.tab === 'prediction' && <PredictionPage />}
        {urlState.tab === 'history' && (
          <HistoryPage onOpenRun={(runId) => updateUrl({ tab: 'training', runId })} />
        )}
      </main>
    </div>
  )
}

export default App

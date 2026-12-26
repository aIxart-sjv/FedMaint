import { useEffect, useRef, useState } from 'react'
import { ApiError, getRun, getRunRounds } from '../api/client'
import type { RoundItem, RunDetail } from '../types/api'

export function mergeRounds(existing: RoundItem[], incoming: RoundItem[]): RoundItem[] {
  const byRound = new Map<number, RoundItem>()
  for (const item of existing) {
    byRound.set(item.round_no, item)
  }
  for (const item of incoming) {
    byRound.set(item.round_no, item)
  }
  return Array.from(byRound.values()).sort((a, b) => a.round_no - b.round_no)
}

export function isTerminalStatus(status: string | undefined): boolean {
  return status === 'succeeded' || status === 'failed'
}

export interface RunPollingState {
  run: RunDetail | null
  rounds: RoundItem[]
  loading: boolean
  error: string | null
  polling: boolean
}

export function useRunPolling(
  runId: string | null,
  onStatusUpdate?: (run: RunDetail) => void,
): RunPollingState {
  const [state, setState] = useState<{
    forRunId: string | null
    run: RunDetail | null
    rounds: RoundItem[]
    loading: boolean
    error: string | null
    polling: boolean
  }>({
    forRunId: null,
    run: null,
    rounds: [],
    loading: false,
    error: null,
    polling: false,
  })
  const lastRoundRef = useRef<number>(0)
  const callbackRef = useRef(onStatusUpdate)

  useEffect(() => {
    callbackRef.current = onStatusUpdate
  }, [onStatusUpdate])

  useEffect(() => {
    if (!runId) {
      lastRoundRef.current = 0
      return
    }

    const activeRunId = runId
    let cancelled = false
    let timerId: number | undefined
    const controller = new AbortController()
    lastRoundRef.current = 0

    async function fetchOnce(): Promise<boolean> {
      try {
        const detail = await getRun(activeRunId, controller.signal)
        if (cancelled) {
          return true
        }
        callbackRef.current?.(detail)

        let nextRounds: RoundItem[] = []
        if (detail.method === 'fedavg') {
          const roundResp = await getRunRounds(
            activeRunId,
            lastRoundRef.current,
            controller.signal,
          )
          if (cancelled) {
            return true
          }
          nextRounds = roundResp.rounds
        }

        const terminal = isTerminalStatus(detail.status)
        setState((prev) => {
          const base = prev.forRunId === activeRunId ? prev.rounds : []
          const merged = nextRounds.length > 0 ? mergeRounds(base, nextRounds) : base
          lastRoundRef.current = merged[merged.length - 1]?.round_no ?? 0
          return {
            forRunId: activeRunId,
            run: detail,
            rounds: merged,
            loading: false,
            error: null,
            polling: !terminal,
          }
        })
        return terminal
      } catch (err) {
        if (cancelled || controller.signal.aborted) {
          return true
        }
        const message =
          err instanceof ApiError
            ? err.detail
            : err instanceof Error
              ? err.message
              : 'Failed to load run status.'
        const isNotFound = err instanceof ApiError && err.status === 404
        setState((prev) => ({
          forRunId: activeRunId,
          run: prev.forRunId === activeRunId ? prev.run : null,
          rounds: prev.forRunId === activeRunId ? prev.rounds : [],
          loading: false,
          error: message,
          polling: !isNotFound,
        }))
        return isNotFound
      }
    }

    async function loop(): Promise<void> {
      const done = await fetchOnce()
      if (!done && !cancelled) {
        timerId = window.setTimeout(() => {
          void loop()
        }, 2000)
      }
    }

    void loop()

    return () => {
      cancelled = true
      controller.abort()
      if (timerId !== undefined) {
        window.clearTimeout(timerId)
      }
    }
  }, [runId])

  if (!runId) {
    return { run: null, rounds: [], loading: false, error: null, polling: false }
  }
  if (state.forRunId !== runId) {
    return { run: null, rounds: [], loading: true, error: null, polling: false }
  }
  return {
    run: state.run,
    rounds: state.rounds,
    loading: state.loading,
    error: state.error,
    polling: state.polling,
  }
}

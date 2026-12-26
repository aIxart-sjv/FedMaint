import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { mergeRounds } from '../hooks/useRunPolling'
import { HistoryPage } from '../pages/HistoryPage'
import { OverviewPage } from '../pages/OverviewPage'
import { PredictionPage } from '../pages/PredictionPage'
import type { RoundItem } from '../types/api'

function makeRound(roundNo: number, loss: number): RoundItem {
  return {
    round_no: roundNo,
    elapsed_ms: 100,
    clients: [
      { factory_id: 'F1', count: 10, loss, optimizer_steps: 2, elapsed_ms: 10 },
    ],
    metrics: {
      round_no: roundNo,
      broadcast_state_sha256: 'abc',
      previous_aggregate_sha256: null,
      matches_previous_aggregate: roundNo === 1 ? null : true,
      aggregate_state_sha256: 'def',
      selected_threshold: 0.5,
      validation_metrics_selected: null,
      validation_metrics_fixed_0_5: null,
    },
  }
}

describe('Dashboard core invariants', () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('deduplicates and sorts polled rounds cleanly across reconnects', () => {
    const merged = mergeRounds(
      [makeRound(2, 0.8), makeRound(1, 0.9)],
      [makeRound(2, 0.79), makeRound(3, 0.7)],
    )
    expect(merged.map((r) => r.round_no)).toEqual([1, 2, 3])
    expect(merged[1].clients[0].loss).toBe(0.79)
  })

  it('renders ConfusionMatrix with actual classes on rows and predicted on columns', () => {
    render(<ConfusionMatrix title="FedAvg IID" tp={18} fp={28} tn={1421} fn={33} threshold={0.5} />)
    expect(screen.getByText('Actual Normal (0)')).toBeInTheDocument()
    expect(screen.getByText('Actual Failure (1)')).toBeInTheDocument()
    expect(screen.getByText('Predicted Normal (0)')).toBeInTheDocument()
    expect(screen.getByText('Predicted Failure (1)')).toBeInTheDocument()
    expect(screen.getByText('33')).toBeInTheDocument()
    expect(screen.getByText('FN (missed failure)')).toBeInTheDocument()
  })

  it('shows empty first-run action on Overview when no completed global model exists', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ items: [], total: 0, limit: 50, offset: 0 }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    const onNavigateTab = vi.fn()
    render(
      <OverviewPage
        health={{ status: 'ok', database: 'ready', database_mode: 'file', detail: null }}
        healthError={null}
        onOpenRun={vi.fn()}
        onNavigateTab={onNavigateTab}
      />,
    )
    expect(await screen.findByText('No completed global FedAvg model yet')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Start first training run' }))
    expect(onNavigateTab).toHaveBeenCalledWith('training')
  })

  it('displays failed runs and sanitized error summary in History', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          items: [
            {
              run_id: 'orphaned-run-1',
              group_id: null,
              method: 'fedavg',
              mode: 'iid',
              evaluation_split: 'validation',
              status: 'failed',
              config: { seed: 11 },
              split_hash: 'abc',
              progress: { completed_rounds: 0, requested_rounds: 2 },
              created_at: '2026-12-24T00:00:00Z',
              started_at: '2026-12-24T00:00:01Z',
              ended_at: '2026-12-24T00:00:05Z',
              error: 'Orphaned worker reconciled after API restart.',
            },
          ],
          total: 1,
          limit: 100,
          offset: 0,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    )
    render(<HistoryPage onOpenRun={vi.fn()} />)
    expect(await screen.findByText('orphaned-run-1')).toBeInTheDocument()
    expect(screen.getByText('failed')).toBeInTheDocument()
    expect(screen.getByText(/Orphaned worker reconciled/)).toBeInTheDocument()
  })

  it('validates prediction inputs, clears stale output on edit, and avoids safe-to-operate text', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
    fetchMock.mockImplementation(async (input) => {
      const url = String(input)
      if (url.startsWith('/api/runs?')) {
        return new Response(
          JSON.stringify({
            items: [
              {
                run_id: 'r1',
                group_id: null,
                method: 'fedavg',
                mode: 'iid',
                evaluation_split: 'validation',
                status: 'succeeded',
                config: { seed: 11 },
                split_hash: 'h1',
                progress: { completed_rounds: 2, requested_rounds: 2 },
                created_at: '2026-12-24T00:00:00Z',
                started_at: '2026-12-24T00:00:00Z',
                ended_at: '2026-12-24T00:00:05Z',
                error: null,
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      if (url === '/api/runs/r1') {
        return new Response(
          JSON.stringify({
            run_id: 'r1',
            group_id: null,
            method: 'fedavg',
            mode: 'iid',
            evaluation_split: 'validation',
            status: 'succeeded',
            config: { seed: 11 },
            split_hash: 'h1',
            progress: { completed_rounds: 2, requested_rounds: 2 },
            created_at: '2026-12-24T00:00:00Z',
            started_at: '2026-12-24T00:00:00Z',
            ended_at: '2026-12-24T00:00:05Z',
            error: null,
            models: [
              {
                model_id: 'm-global',
                run_id: 'r1',
                factory_id: null,
                checksum: 'sha',
                threshold: 0.5,
                transform_version: 'ai4i-fixed-v1',
                evaluations: [],
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      if (url === '/api/predict') {
        return new Response(
          JSON.stringify({
            model_id: 'm-global',
            run_id: 'r1',
            failure_score: 0.42,
            threshold: 0.5,
            predicted_failure: false,
            warnings: ['Snapshot classifier only.'],
            transform_version: 'ai4i-fixed-v1',
            score_note: 'Snapshot failure score.',
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      throw new Error(`Unexpected URL: ${url}`)
    })

    const { container } = render(<PredictionPage />)
    await screen.findByText(/FEDAVG IID · seed 11/)

    fireEvent.click(screen.getByRole('button', { name: 'Score Reading' }))
    expect(await screen.findByText('0.420000')).toBeInTheDocument()
    expect(container.textContent?.toLowerCase()).not.toContain('safe to operate')

    // Changing any sensor input clears stale prediction result immediately.
    fireEvent.change(screen.getByLabelText('Air temperature (K)'), { target: { value: '0' } })
    await waitFor(() => {
      expect(screen.queryByText('0.420000')).not.toBeInTheDocument()
    })

    // Submitting invalid value (0 K) displays inline error without hitting /api/predict.
    fireEvent.click(screen.getByRole('button', { name: 'Score Reading' }))
    expect(await screen.findByText(/Air temperature must be > 0 K/)).toBeInTheDocument()
  })

  it('selects validation evaluation over test evaluation on Overview when both exist', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input)
      if (url.startsWith('/api/runs?')) {
        return new Response(
          JSON.stringify({
            items: [
              {
                run_id: 'fed-s33',
                group_id: null,
                method: 'fedavg',
                mode: 'noniid',
                evaluation_split: 'validation',
                status: 'succeeded',
                config: { seed: 33 },
                split_hash: 'h1',
                progress: { completed_rounds: 20, requested_rounds: 20 },
                created_at: '2026-12-24T09:02:00Z',
                started_at: '2026-12-24T09:02:00Z',
                ended_at: '2026-12-24T09:03:00Z',
                error: null,
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      return new Response(
        JSON.stringify({
          run_id: 'fed-s33',
          group_id: null,
          method: 'fedavg',
          mode: 'noniid',
          evaluation_split: 'validation',
          status: 'succeeded',
          config: { seed: 33 },
          split_hash: 'h1',
          progress: { completed_rounds: 20, requested_rounds: 20 },
          created_at: '2026-12-24T09:02:00Z',
          started_at: '2026-12-24T09:02:00Z',
          ended_at: '2026-12-24T09:03:00Z',
          error: null,
          models: [
            {
              model_id: 'fed-s33-global',
              run_id: 'fed-s33',
              factory_id: null,
              checksum: 'sha',
              threshold: 0.68,
              transform_version: 'ai4i-fixed-v1',
              evaluations: [
                {
                  split: 'test',
                  threshold_policy: 'selected',
                  metrics: {
                    average_precision: 0.3563,
                    recall: 0.3333,
                    precision: 0.4359,
                    f1: 0.3778,
                    accuracy: 0.9627,
                    tp: 17,
                    fp: 22,
                    tn: 1427,
                    fn: 34,
                    threshold: 0.68,
                    sample_count: 1500,
                    positive_count: 51,
                    undefined_metrics: [],
                  },
                },
                {
                  split: 'validation',
                  threshold_policy: 'selected',
                  metrics: {
                    average_precision: 0.3869,
                    recall: 0.3725,
                    precision: 0.5,
                    f1: 0.427,
                    accuracy: 0.966,
                    tp: 19,
                    fp: 19,
                    tn: 1430,
                    fn: 32,
                    threshold: 0.68,
                    sample_count: 1500,
                    positive_count: 51,
                    undefined_metrics: [],
                  },
                },
              ],
            },
          ],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    })

    render(
      <OverviewPage
        health={{ status: 'ok', database: 'ready', database_mode: 'file', detail: null }}
        healthError={null}
        onOpenRun={vi.fn()}
        onNavigateTab={vi.fn()}
      />,
    )
    expect(await screen.findByText('0.3869')).toBeInTheDocument()
    expect(screen.queryByText('0.3563')).not.toBeInTheDocument()
    expect(screen.getByText('validation')).toBeInTheDocument()
  })
})

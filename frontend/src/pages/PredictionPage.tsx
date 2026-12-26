import { useEffect, useState } from 'react'
import { ApiError, getRun, listRuns, submitPrediction } from '../api/client'
import type { PredictionResponse } from '../types/api'
import { extractSeed } from '../utils/format'

interface ModelOption {
  modelId: string
  label: string
}

interface SensorValues {
  air_temperature: string
  process_temperature: string
  rotational_speed: string
  torque: string
  tool_wear: string
}

const DEFAULT_VALUES: SensorValues = {
  air_temperature: '300.5',
  process_temperature: '310.2',
  rotational_speed: '1500',
  torque: '40.0',
  tool_wear: '120',
}

const SENSOR_FIELDS: Array<{
  key: keyof SensorValues
  label: string
  unit: string
  hint: string
}> = [
  { key: 'air_temperature', label: 'Air temperature', unit: 'K', hint: 'Must be > 0 K' },
  {
    key: 'process_temperature',
    label: 'Process temperature',
    unit: 'K',
    hint: 'Must be > 0 K',
  },
  {
    key: 'rotational_speed',
    label: 'Rotational speed',
    unit: 'rpm',
    hint: 'Must be > 0 rpm',
  },
  { key: 'torque', label: 'Torque', unit: 'Nm', hint: 'Must be ≥ 0 Nm' },
  { key: 'tool_wear', label: 'Tool wear', unit: 'min', hint: 'Must be ≥ 0 min' },
]

export function PredictionPage() {
  const [models, setModels] = useState<ModelOption[]>([])
  const [selectedModelId, setSelectedModelId] = useState<string>('')
  const [values, setValues] = useState<SensorValues>(DEFAULT_VALUES)
  const [fieldErrors, setFieldErrors] = useState<Partial<Record<keyof SensorValues, string>>>({})
  const [apiError, setApiError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [loadingModels, setLoadingModels] = useState<boolean>(true)
  const [submitting, setSubmitting] = useState<boolean>(false)

  useEffect(() => {
    const controller = new AbortController()
    async function loadModels() {
      setLoadingModels(true)
      try {
        const list = await listRuns({ limit: 50, status: 'succeeded' }, controller.signal)
        const details = await Promise.all(
          list.items
            .filter((r) => r.method !== 'compare')
            .slice(0, 20)
            .map((r) => getRun(r.run_id, controller.signal)),
        )
        const options: ModelOption[] = []
        for (const run of details) {
          for (const model of run.models) {
            const factoryPart = model.factory_id ? ` ${model.factory_id}` : ''
            const modePart = run.mode ? ` ${run.mode.toUpperCase()}` : ' POOLED'
            options.push({
              modelId: model.model_id,
              label: `${run.method.toUpperCase()}${modePart}${factoryPart} · seed ${extractSeed(
                run.config,
              )} · thr ${model.threshold.toFixed(2)} (${model.model_id})`,
            })
          }
        }
        setModels(options)
        if (options.length > 0) {
          setSelectedModelId((prev) => prev || options[0].modelId)
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setApiError(err instanceof ApiError ? err.detail : 'Unable to load completed models.')
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoadingModels(false)
        }
      }
    }
    void loadModels()
    return () => controller.abort()
  }, [])

  function updateField(key: keyof SensorValues, next: string) {
    setValues((prev) => ({ ...prev, [key]: next }))
    setFieldErrors((prev) => {
      const copy = { ...prev }
      delete copy[key]
      return copy
    })
    // Clear stale prediction result immediately whenever any input changes.
    setResult(null)
    setApiError(null)
  }

  function validateLocally(): Partial<Record<keyof SensorValues, string>> {
    const errors: Partial<Record<keyof SensorValues, string>> = {}
    for (const field of SENSOR_FIELDS) {
      const num = Number(values[field.key])
      if (values[field.key].trim() === '' || !Number.isFinite(num)) {
        errors[field.key] = 'Enter a finite number.'
        continue
      }
      if (
        (field.key === 'air_temperature' ||
          field.key === 'process_temperature' ||
          field.key === 'rotational_speed') &&
        num <= 0
      ) {
        errors[field.key] = `${field.label} must be > 0 ${field.unit}.`
      }
      if ((field.key === 'torque' || field.key === 'tool_wear') && num < 0) {
        errors[field.key] = `${field.label} must be >= 0 ${field.unit}.`
      }
    }
    return errors
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setResult(null)
    setApiError(null)
    if (!selectedModelId) {
      setApiError('Select a completed model before scoring.')
      return
    }
    const errors = validateLocally()
    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors)
      return
    }
    setSubmitting(true)
    try {
      const response = await submitPrediction({
        model_id: selectedModelId,
        air_temperature: Number(values.air_temperature),
        process_temperature: Number(values.process_temperature),
        rotational_speed: Number(values.rotational_speed),
        torque: Number(values.torque),
        tool_wear: Number(values.tool_wear),
      })
      setResult(response)
    } catch (err) {
      setApiError(err instanceof ApiError ? err.detail : 'Prediction request failed.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="space-y-5">
      <section className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="text-lg font-semibold text-slate-900">Snapshot Failure Scoring</h2>
        <p className="mt-1 text-sm text-slate-600">
          Scores a single five-sensor reading against the selected model&apos;s validation threshold.
          Output is an uncalibrated failure score, never a calibrated probability or time forecast.
        </p>

        <form onSubmit={(e) => void handleSubmit(e)} noValidate className="mt-4 space-y-4">
          <label className="block text-xs font-medium text-slate-700">
            Completed model
            <select
              value={selectedModelId}
              disabled={loadingModels || models.length === 0}
              onChange={(e) => {
                setSelectedModelId(e.target.value)
                setResult(null)
                setApiError(null)
              }}
              className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
            >
              {models.length === 0 && <option value="">No completed models available</option>}
              {models.map((option) => (
                <option key={option.modelId} value={option.modelId}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {SENSOR_FIELDS.map((field) => {
              const err = fieldErrors[field.key]
              return (
                <div key={field.key}>
                  <label
                    htmlFor={`sensor-${field.key}`}
                    className="block text-xs font-medium text-slate-700"
                  >
                    {field.label} ({field.unit})
                  </label>
                  <input
                    id={`sensor-${field.key}`}
                    type="number"
                    step="any"
                    value={values[field.key]}
                    aria-invalid={Boolean(err)}
                    onChange={(e) => updateField(field.key, e.target.value)}
                    className={`mt-1 block w-full rounded-md border px-2.5 py-2 text-sm text-slate-900 ${
                      err ? 'border-red-400 bg-red-50/40' : 'border-slate-300 bg-white'
                    }`}
                  />
                  {err ? (
                    <p role="alert" className="mt-1 text-xs font-medium text-red-700">
                      {err}
                    </p>
                  ) : (
                    <p className="mt-1 text-[11px] text-slate-500">{field.hint}</p>
                  )}
                </div>
              )
            })}
          </div>

          <button
            type="submit"
            disabled={submitting || !selectedModelId}
            className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-400"
          >
            {submitting ? 'Scoring…' : 'Score Reading'}
          </button>
        </form>
      </section>

      {apiError && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
          {apiError}
        </div>
      )}

      {result && (
        <section className="space-y-4 rounded-lg border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Prediction Output</h3>
              <p className="font-mono text-xs text-slate-500">
                model_id={result.model_id} · transform={result.transform_version}
              </p>
            </div>
            <span
              className={`rounded-full border px-3 py-1 text-xs font-semibold uppercase tracking-wide ${
                result.predicted_failure
                  ? 'border-red-300 bg-red-50 text-red-800'
                  : 'border-slate-300 bg-slate-100 text-slate-800'
              }`}
            >
              {result.predicted_failure
                ? 'Predicted: Failure (flagged for inspection)'
                : 'Predicted: Below failure threshold'}
            </span>
          </div>

          <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
              <dt className="text-xs text-slate-500">Failure score</dt>
              <dd className="mt-0.5 font-mono text-xl font-bold text-slate-900">
                {result.failure_score.toFixed(6)}
              </dd>
            </div>
            <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
              <dt className="text-xs text-slate-500">Decision threshold</dt>
              <dd className="mt-0.5 font-mono text-xl font-bold text-slate-900">
                {result.threshold.toFixed(2)}
              </dd>
            </div>
            <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
              <dt className="text-xs text-slate-500">Rule</dt>
              <dd className="mt-0.5 font-mono text-sm font-semibold text-slate-800">
                score ≥ threshold
              </dd>
            </div>
          </dl>

          {result.warnings.length > 0 && (
            <div className="space-y-1 rounded-md border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900">
              <div className="font-semibold">Warnings & Limitations</div>
              <ul className="list-disc pl-4">
                {result.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}
    </div>
  )
}

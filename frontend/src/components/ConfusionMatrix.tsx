interface ConfusionMatrixProps {
  title: string
  tp: number
  fp: number
  tn: number
  fn: number
  threshold: number
}

export function ConfusionMatrix({ title, tp, fp, tn, fn, threshold }: ConfusionMatrixProps) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
        <span className="text-xs text-slate-600">Threshold: {threshold.toFixed(2)} (score ≥ thr)</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-center text-sm" aria-label={`Confusion matrix for ${title}`}>
          <thead>
            <tr>
              <th scope="col" className="border border-slate-200 bg-slate-50 px-3 py-2 text-left text-xs font-semibold text-slate-600">
                Actual \ Predicted
              </th>
              <th scope="col" className="border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
                Predicted Normal (0)
              </th>
              <th scope="col" className="border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
                Predicted Failure (1)
              </th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row" className="border border-slate-200 bg-slate-50 px-3 py-2.5 text-left text-xs font-semibold text-slate-700">
                Actual Normal (0)
              </th>
              <td className="border border-slate-200 bg-emerald-50/70 px-3 py-2.5 font-mono text-slate-900">
                <div className="text-base font-semibold">{tn}</div>
                <div className="text-[11px] text-emerald-800">TN</div>
              </td>
              <td className="border border-slate-200 bg-amber-50/80 px-3 py-2.5 font-mono text-slate-900">
                <div className="text-base font-semibold">{fp}</div>
                <div className="text-[11px] text-amber-800">FP (false alarm)</div>
              </td>
            </tr>
            <tr>
              <th scope="row" className="border border-slate-200 bg-slate-50 px-3 py-2.5 text-left text-xs font-semibold text-slate-700">
                Actual Failure (1)
              </th>
              <td className="border border-slate-200 bg-red-50/80 px-3 py-2.5 font-mono text-slate-900">
                <div className="text-base font-semibold">{fn}</div>
                <div className="text-[11px] text-red-800">FN (missed failure)</div>
              </td>
              <td className="border border-slate-200 bg-emerald-50/70 px-3 py-2.5 font-mono text-slate-900">
                <div className="text-base font-semibold">{tp}</div>
                <div className="text-[11px] text-emerald-800">TP</div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  )
}

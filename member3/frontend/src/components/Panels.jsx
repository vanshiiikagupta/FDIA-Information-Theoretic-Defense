import React from 'react'
import { Card, Pill, levelStyle, num, pct } from './ui.jsx'
import { DetectorComparisonBars, LeakageBars } from './Charts.jsx'

const ACTION_STYLE = {
  ACCEPT: 'bg-emerald-500/15 text-emerald-300',
  MONITOR: 'bg-yellow-500/15 text-yellow-200',
  ISOLATE_AND_SUBSTITUTE: 'bg-orange-500/15 text-orange-300',
  SAFE_FALLBACK: 'bg-red-500/15 text-red-300',
}

const DETECTOR_LABELS = {
  baseline_residual: 'Residual (3 sigma)',
  pcs_only: 'PCS only',
  crypto_only: 'Crypto only',
  hybrid: 'Adaptive hybrid',
}

export function MitigationPanel({ latest }) {
  if (!latest) {
    return (
      <Card title="Mitigation">
        <p className="text-sm text-slate-400">Waiting for telemetry...</p>
      </Card>
    )
  }
  const m = latest.mitigation
  const d = latest.detection
  const truth = latest.ground_truth
  return (
    <Card title="Mitigation" subtitle={`Snapshot #${latest.sample_id}`}>
      <div className="flex flex-wrap items-center gap-2">
        <Pill className={ACTION_STYLE[m.action] ?? 'bg-slate-700 text-slate-200'}>{m.action}</Pill>
        {m.operator_review && <Pill className="bg-red-500/20 text-red-300">operator review</Pill>}
      </div>
      <p className="mt-3 text-sm text-slate-300">{m.message}</p>

      {m.isolated_buses.length > 0 && m.action !== 'SAFE_FALLBACK' && (
        <p className="mt-2 text-xs text-slate-400">
          Isolated buses: <span className="text-amber-300">{m.isolated_buses.join(', ')}</span>
          {' '}(fallback: {m.fallback_source.replace(/_/g, ' ')})
        </p>
      )}

      {d.reasons.length > 0 && (
        <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-slate-400">
          {d.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}

      <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
        <div className="mb-1 font-medium text-slate-300">Simulation ground truth</div>
        {truth.label ? (
          <div className="text-slate-400">
            Attack: <span className="text-slate-200">{truth.attack_type?.replace(/_/g, ' ')}</span> via{' '}
            <span className="text-slate-200">{truth.channel?.replace(/_/g, ' ')}</span>, bus{' '}
            {truth.attacked_buses.join(', ')} -{' '}
            {d.predicted_attack ? (
              <span className="text-emerald-300">detected</span>
            ) : (
              <span className="text-red-300">missed</span>
            )}
          </div>
        ) : (
          <div className="text-slate-400">
            No attack -{' '}
            {d.predicted_attack ? (
              <span className="text-red-300">false alarm</span>
            ) : (
              <span className="text-emerald-300">correctly accepted</span>
            )}
          </div>
        )}
      </div>
    </Card>
  )
}

export function AlertFeed({ alerts }) {
  return (
    <Card title="Alert feed" subtitle="Most recent attack decisions">
      {alerts.length === 0 ? (
        <p className="text-sm text-slate-400">No alerts yet.</p>
      ) : (
        <ul className="max-h-64 space-y-2 overflow-y-auto pr-1">
          {alerts.map((a) => {
            const s = levelStyle(a.level)
            return (
              <li key={a.sample_id} className={`rounded-lg px-3 py-2 text-xs ring-1 ${s.bg} ${s.ring}`}>
                <div className="flex items-center justify-between">
                  <span className={`font-semibold ${s.text}`}>{a.level}</span>
                  <span className="text-slate-500">#{a.sample_id}</span>
                </div>
                <div className="mt-0.5 text-slate-300">
                  risk {num(a.risk, 2)} - {a.action.replace(/_/g, ' ').toLowerCase()}
                  {a.crypto_mismatch_count > 0 && `, ${a.crypto_mismatch_count} hash failure(s)`}
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </Card>
  )
}

export function LivePerformance({ live }) {
  if (!live) return null
  const rows = Object.entries(live.detectors)
  return (
    <Card
      title="Live detector comparison"
      subtitle={`${live.steps} snapshots processed this session (simulated labels)`}
    >
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="text-slate-400">
            <tr>
              <th className="py-1 pr-3 font-medium">Detector</th>
              <th className="px-2 font-medium">TP</th>
              <th className="px-2 font-medium">FP</th>
              <th className="px-2 font-medium">TN</th>
              <th className="px-2 font-medium">FN</th>
              <th className="px-2 font-medium">Recall</th>
              <th className="px-2 font-medium">Precision</th>
              <th className="px-2 font-medium">F1</th>
            </tr>
          </thead>
          <tbody className="text-slate-200">
            {rows.map(([name, m]) => (
              <tr key={name} className={name === 'hybrid' ? 'bg-slate-800/60' : ''}>
                <td className="py-1 pr-3">{DETECTOR_LABELS[name] ?? name}</td>
                <td className="px-2">{m.tp}</td>
                <td className="px-2">{m.fp}</td>
                <td className="px-2">{m.tn}</td>
                <td className="px-2">{m.fn}</td>
                <td className="px-2">{pct(m.recall)}</td>
                <td className="px-2">{pct(m.precision)}</td>
                <td className="px-2">{pct(m.f1_score)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

export function LeakagePanel({ leakage, latest }) {
  if (!leakage) return null
  if (!leakage.available) {
    return (
      <Card title="Information leakage risk">
        <p className="text-sm text-slate-400">{leakage.reason}</p>
      </Card>
    )
  }
  const factor = latest?.detection.leakage_factor ?? leakage.effective_ilrs / 100
  return (
    <Card
      title="Information leakage risk (ILRS)"
      subtitle="Mutual information between sensor values and telemetry hashes"
      right={
        <Pill className={leakage.all_bounds_valid ? 'bg-emerald-500/15 text-emerald-300' : 'bg-red-500/15 text-red-300'}>
          bound {leakage.all_bounds_valid ? 'valid' : 'violated'}
        </Pill>
      }
    >
      <div className="mb-3 grid grid-cols-3 gap-2 text-center text-xs">
        <div className="rounded-lg bg-slate-950 p-2">
          <div className="text-slate-400">Raw ILRS</div>
          <div className="text-lg font-semibold text-slate-100">{num(leakage.raw_ilrs, 1)}%</div>
        </div>
        <div className="rounded-lg bg-slate-950 p-2">
          <div className="text-slate-400">Sample-size floor</div>
          <div className="text-lg font-semibold text-slate-100">{num(leakage.noise_floor_ilrs, 1)}%</div>
        </div>
        <div className="rounded-lg bg-slate-950 p-2">
          <div className="text-slate-400">Effective ILRS</div>
          <div className="text-lg font-semibold text-pink-300">{num(leakage.effective_ilrs, 1)}%</div>
        </div>
      </div>
      <LeakageBars perSensor={leakage.per_sensor} />
      <p className="mt-2 text-xs text-slate-500">
        The raw mutual-information estimate is biased upward on finite samples, so the detector only reacts to the
        part above that floor. Current leakage lowers the PCS threshold by {pct(0.25 * factor)}.
        Based on {leakage.records_analyzed} records.
      </p>
    </Card>
  )
}

export function EvaluationPanel({ evaluation, loading, onRun }) {
  return (
    <Card
      title="Benchmark evaluation"
      subtitle="Balanced synthetic benchmark; compares all four detectors"
      right={
        <button
          onClick={onRun}
          disabled={loading}
          className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-50"
        >
          {loading ? 'Running...' : evaluation ? 'Re-run' : 'Run evaluation'}
        </button>
      }
    >
      {!evaluation ? (
        <p className="text-sm text-slate-400">
          Runs 600 labelled scenarios (half attacked) through every detector and reports precision, recall, F1,
          false-alarm rate and execution time.
        </p>
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400">
                <tr>
                  <th className="py-1 pr-3 font-medium">Detector</th>
                  <th className="px-2 font-medium">Accuracy</th>
                  <th className="px-2 font-medium">Precision</th>
                  <th className="px-2 font-medium">Recall</th>
                  <th className="px-2 font-medium">F1</th>
                  <th className="px-2 font-medium">False alarm</th>
                  <th className="px-2 font-medium">ms / snapshot</th>
                </tr>
              </thead>
              <tbody className="text-slate-200">
                {Object.entries(evaluation.detectors).map(([name, m]) => (
                  <tr key={name} className={name === 'hybrid' ? 'bg-slate-800/60' : ''}>
                    <td className="py-1 pr-3">{DETECTOR_LABELS[name] ?? name}</td>
                    <td className="px-2">{pct(m.accuracy)}</td>
                    <td className="px-2">{pct(m.precision)}</td>
                    <td className="px-2">{pct(m.recall)}</td>
                    <td className="px-2">{pct(m.f1_score)}</td>
                    <td className="px-2">{pct(m.false_alarm_rate)}</td>
                    <td className="px-2">{num(m.mean_time_ms, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 grid gap-4 lg:grid-cols-2">
            <DetectorComparisonBars detectors={evaluation.detectors} />
            <RecallByCase evaluation={evaluation} />
          </div>

          <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs text-slate-300">
            <span className="font-medium text-slate-100">Mitigation: </span>
            {evaluation.mitigation.rmse_reduction_pct != null ? (
              <>
                voltage error fell from {num(evaluation.mitigation.mean_rmse_before, 4)} to{' '}
                {num(evaluation.mitigation.mean_rmse_after, 4)} pu RMSE on detected attacks (
                {num(evaluation.mitigation.rmse_reduction_pct, 1)}% lower).
              </>
            ) : (
              'no attacks were mitigated in this run.'
            )}
            <span className="ml-2 text-slate-500">
              Synthetic data; results do not establish real-world performance.
            </span>
          </div>
        </>
      )}
    </Card>
  )
}

function RecallByCase({ evaluation }) {
  const rows = Object.entries(evaluation.recall_by_type_and_channel)
  return (
    <div className="overflow-x-auto">
      <div className="mb-1 text-xs font-medium text-slate-300">Recall by attack type and channel</div>
      <table className="w-full text-left text-xs">
        <thead className="text-slate-400">
          <tr>
            <th className="py-1 pr-3 font-medium">Case</th>
            <th className="px-2 font-medium">PCS</th>
            <th className="px-2 font-medium">Crypto</th>
            <th className="px-2 font-medium">Hybrid</th>
            <th className="px-2 font-medium">n</th>
          </tr>
        </thead>
        <tbody className="text-slate-200">
          {rows.map(([name, r]) => (
            <tr key={name}>
              <td className="py-1 pr-3">{name.replace(/_/g, ' ').replace('/', ' / ')}</td>
              <td className="px-2">{r.pcs_only ? pct(r.pcs_only.recall, 0) : '-'}</td>
              <td className="px-2">{r.crypto_only ? pct(r.crypto_only.recall, 0) : '-'}</td>
              <td className="px-2 font-medium">{r.hybrid ? pct(r.hybrid.recall, 0) : '-'}</td>
              <td className="px-2 text-slate-500">{r.hybrid?.total ?? 0}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-slate-500">
        Compromised-sensor bias that stays below the PCS threshold is not detectable by this design.
      </p>
    </div>
  )
}

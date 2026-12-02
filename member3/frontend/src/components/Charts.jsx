import React from 'react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  Cell,
  ReferenceLine,
} from 'recharts'

const AXIS = { stroke: '#64748b', fontSize: 11 }
const GRID = '#1e293b'
const TOOLTIP = {
  contentStyle: { background: '#0f172a', border: '1px solid #334155', borderRadius: 8, fontSize: 12 },
  labelStyle: { color: '#cbd5e1' },
}

// Red dot where the hybrid detector raised an attack decision.
function DecisionDot({ cx, cy, payload }) {
  if (cx === undefined || cy === undefined || !payload) return null
  if (!payload.predicted_attack) return <circle cx={cx} cy={cy} r={2} fill="#38bdf8" />
  return <circle cx={cx} cy={cy} r={5} fill="#f87171" stroke="#7f1d1d" strokeWidth={1} />
}

export function PcsTimeline({ history }) {
  const data = history.map((h) => ({
    step: h.sample_id,
    pcs: Number(h.pcs.toFixed(3)),
    threshold: Number(h.effective_threshold.toFixed(3)),
    predicted_attack: h.predicted_attack,
  }))
  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
          <XAxis dataKey="step" {...AXIS} />
          <YAxis {...AXIS} domain={[0, 'auto']} />
          <Tooltip {...TOOLTIP} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Line
            type="monotone"
            dataKey="pcs"
            name="PCS"
            stroke="#38bdf8"
            strokeWidth={2}
            dot={<DecisionDot />}
            isAnimationActive={false}
          />
          <Line
            type="stepAfter"
            dataKey="threshold"
            name="Adaptive threshold"
            stroke="#fbbf24"
            strokeDasharray="5 4"
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function RiskTimeline({ history }) {
  const data = history.map((h) => ({
    step: h.sample_id,
    risk: Number(h.risk.toFixed(3)),
    crypto_failures: h.crypto_mismatch_count,
  }))
  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
          <XAxis dataKey="step" {...AXIS} />
          <YAxis {...AXIS} domain={[0, 1]} />
          <Tooltip {...TOOLTIP} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <ReferenceLine y={0.5} stroke="#fb923c" strokeDasharray="4 4" label={{ value: 'attack', fill: '#fb923c', fontSize: 10 }} />
          <Line type="monotone" dataKey="risk" name="Hybrid risk" stroke="#a78bfa" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line type="stepAfter" dataKey="crypto_failures" name="Fingerprint failures" stroke="#f472b6" dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function ZScoreBars({ buses }) {
  const data = (buses ?? []).map((b) => ({
    bus: `B${b.bus_id}`,
    z: Number(b.z_score.toFixed(2)),
    suspicious: b.suspicious,
  }))
  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
          <XAxis dataKey="bus" {...AXIS} />
          <YAxis {...AXIS} />
          <Tooltip {...TOOLTIP} />
          <ReferenceLine y={3} stroke="#64748b" strokeDasharray="4 4" />
          <ReferenceLine y={-3} stroke="#64748b" strokeDasharray="4 4" />
          <Bar dataKey="z" name="Voltage z-score" isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.bus} fill={d.suspicious ? '#f87171' : '#38bdf8'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function DetectorComparisonBars({ detectors }) {
  const labels = {
    baseline_residual: 'Residual',
    pcs_only: 'PCS only',
    crypto_only: 'Crypto only',
    hybrid: 'Hybrid',
  }
  const data = Object.entries(detectors).map(([key, m]) => ({
    detector: labels[key] ?? key,
    Precision: Number(m.precision.toFixed(3)),
    Recall: Number(m.recall.toFixed(3)),
    F1: Number(m.f1_score.toFixed(3)),
  }))
  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
          <XAxis dataKey="detector" {...AXIS} />
          <YAxis {...AXIS} domain={[0, 1]} />
          <Tooltip {...TOOLTIP} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey="Precision" fill="#38bdf8" isAnimationActive={false} />
          <Bar dataKey="Recall" fill="#a78bfa" isAnimationActive={false} />
          <Bar dataKey="F1" fill="#34d399" isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function LeakageBars({ perSensor }) {
  const data = Object.entries(perSensor).map(([sensor, m]) => ({
    sensor: sensor.replace('_', ' '),
    'Mutual information (bits)': Number(m.mutual_information.toFixed(3)),
    'Empirical bound (bits)': Number(m.empirical_bound.toFixed(3)),
  }))
  return (
    <div className="h-56">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
          <XAxis dataKey="sensor" {...AXIS} />
          <YAxis {...AXIS} />
          <Tooltip {...TOOLTIP} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey="Mutual information (bits)" fill="#f472b6" isAnimationActive={false} />
          <Bar dataKey="Empirical bound (bits)" fill="#475569" isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

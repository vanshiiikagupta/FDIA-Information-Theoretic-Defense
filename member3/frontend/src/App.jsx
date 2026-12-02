import React, { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import { Card, Pill, Stat, levelStyle, num } from './components/ui.jsx'
import GridFlow from './components/GridFlow.jsx'
import { PcsTimeline, RiskTimeline, ZScoreBars } from './components/Charts.jsx'
import {
  AlertFeed,
  EvaluationPanel,
  LeakagePanel,
  LivePerformance,
  MitigationPanel,
} from './components/Panels.jsx'

const HISTORY_LIMIT = 60
const ALERT_LIMIT = 30
const ATTACK_TYPES = ['random_spike', 'stealth_bias', 'multi_bus']
const CHANNELS = ['in_transit', 'compromised_sensor']

const label = (s) => s.replace(/_/g, ' ')

export default function App() {
  const [grid, setGrid] = useState(null)
  const [config, setConfig] = useState(null)
  const [latest, setLatest] = useState(null)
  const [history, setHistory] = useState([])
  const [alerts, setAlerts] = useState([])
  const [live, setLive] = useState(null)
  const [leakage, setLeakage] = useState(null)
  const [evaluation, setEvaluation] = useState(null)
  const [evaluating, setEvaluating] = useState(false)

  const [running, setRunning] = useState(true)
  const [intervalMs, setIntervalMs] = useState(1500)
  const [attackProb, setAttackProb] = useState(0.3)
  const [attackType, setAttackType] = useState('random_spike')
  const [channel, setChannel] = useState('in_transit')
  const [error, setError] = useState(null)

  const inFlight = useRef(false)

  const refreshSide = useCallback(async () => {
    try {
      const [l, lk] = await Promise.all([api.live(), api.leakage()])
      setLive(l)
      setLeakage(lk)
    } catch (e) {
      setError(e.message)
    }
  }, [])

  const runStep = useCallback(
    async (body = {}) => {
      if (inFlight.current) return
      inFlight.current = true
      try {
        const result = await api.step(body)
        setLatest(result)
        setError(null)
        const d = result.detection
        setHistory((h) =>
          [
            ...h,
            {
              sample_id: result.sample_id,
              pcs: d.pcs,
              effective_threshold: d.effective_threshold,
              risk: d.risk,
              predicted_attack: d.predicted_attack,
              crypto_mismatch_count: d.crypto_mismatch_count,
            },
          ].slice(-HISTORY_LIMIT),
        )
        if (d.predicted_attack) {
          setAlerts((a) =>
            [
              {
                sample_id: result.sample_id,
                level: d.level,
                risk: d.risk,
                action: result.mitigation.action,
                crypto_mismatch_count: d.crypto_mismatch_count,
              },
              ...a,
            ].slice(0, ALERT_LIMIT),
          )
        }
        if (result.sample_id % 5 === 0) refreshSide()
      } catch (e) {
        setError(`Cannot reach the backend: ${e.message}`)
      } finally {
        inFlight.current = false
      }
    },
    [refreshSide],
  )

  // Initial load
  useEffect(() => {
    api.grid().then(setGrid).catch((e) => setError(`Cannot reach the backend: ${e.message}`))
    api.config().then(setConfig).catch(() => {})
    refreshSide()
  }, [refreshSide])

  // Polling loop
  useEffect(() => {
    if (!running) return undefined
    const id = setInterval(() => runStep(), intervalMs)
    return () => clearInterval(id)
  }, [running, intervalMs, runStep])

  const changeAttackProb = async (value) => {
    setAttackProb(value)
    try {
      setConfig(await api.settings(value))
    } catch (e) {
      setError(e.message)
    }
  }

  const reset = async () => {
    try {
      await api.reset()
      setLatest(null)
      setHistory([])
      setAlerts([])
      setEvaluation(null)
      await refreshSide()
      setConfig(await api.config())
    } catch (e) {
      setError(e.message)
    }
  }

  const runEvaluation = async () => {
    setEvaluating(true)
    try {
      setEvaluation(await api.evaluation(600))
      setError(null)
    } catch (e) {
      setError(e.message)
    } finally {
      setEvaluating(false)
    }
  }

  const d = latest?.detection
  const lvl = levelStyle(d?.level)

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-[1400px] space-y-4 p-4 lg:p-6">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold">SCADA monitoring - FDIA hybrid defence</h1>
            <p className="text-xs text-slate-400">
              IEEE 14-bus simulation: physical consistency + cryptographic verification + leakage risk
            </p>
          </div>
          <div className="flex items-center gap-2">
            {config && (
              <Pill className="bg-slate-800 text-slate-300">
                crypto: {config.crypto_backend}
              </Pill>
            )}
            <Pill className={running ? 'bg-emerald-500/15 text-emerald-300' : 'bg-slate-800 text-slate-400'}>
              {running ? 'live' : 'paused'}
            </Pill>
          </div>
        </header>

        {error && (
          <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-2 text-sm text-red-300">
            {error}
          </div>
        )}

        {/* Controls */}
        <Card>
          <div className="flex flex-wrap items-end gap-4 text-xs">
            <button
              onClick={() => setRunning((r) => !r)}
              className="rounded-lg bg-slate-800 px-3 py-2 font-medium hover:bg-slate-700"
            >
              {running ? 'Pause' : 'Resume'}
            </button>
            <button
              onClick={() => runStep({ force_attack: false })}
              className="rounded-lg bg-slate-800 px-3 py-2 font-medium hover:bg-slate-700"
            >
              Send normal snapshot
            </button>

            <div className="flex items-end gap-2 rounded-lg border border-slate-800 p-2">
              <label className="flex flex-col gap-1 text-slate-400">
                Attack type
                <select
                  value={attackType}
                  onChange={(e) => setAttackType(e.target.value)}
                  className="rounded bg-slate-800 px-2 py-1.5 text-slate-100"
                >
                  {ATTACK_TYPES.map((t) => (
                    <option key={t} value={t}>{label(t)}</option>
                  ))}
                </select>
              </label>
              <label className="flex flex-col gap-1 text-slate-400">
                Channel
                <select
                  value={channel}
                  onChange={(e) => setChannel(e.target.value)}
                  className="rounded bg-slate-800 px-2 py-1.5 text-slate-100"
                >
                  {CHANNELS.map((c) => (
                    <option key={c} value={c}>{label(c)}</option>
                  ))}
                </select>
              </label>
              <button
                onClick={() => runStep({ force_attack: true, attack_type: attackType, channel })}
                className="rounded-lg bg-red-600 px-3 py-2 font-medium text-white hover:bg-red-500"
              >
                Inject attack
              </button>
            </div>

            <label className="flex flex-col gap-1 text-slate-400">
              Random attack rate: {Math.round(attackProb * 100)}%
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={attackProb}
                onChange={(e) => changeAttackProb(Number(e.target.value))}
              />
            </label>

            <label className="flex flex-col gap-1 text-slate-400">
              Update every
              <select
                value={intervalMs}
                onChange={(e) => setIntervalMs(Number(e.target.value))}
                className="rounded bg-slate-800 px-2 py-1.5 text-slate-100"
              >
                <option value={500}>0.5 s</option>
                <option value={1000}>1 s</option>
                <option value={1500}>1.5 s</option>
                <option value={3000}>3 s</option>
              </select>
            </label>

            <button
              onClick={reset}
              className="ml-auto rounded-lg border border-slate-700 px-3 py-2 font-medium text-slate-300 hover:bg-slate-800"
            >
              Reset session
            </button>
          </div>
        </Card>

        {/* KPIs */}
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <Stat label="Status" value={d?.level ?? '-'} valueClass={lvl.text} hint={d?.localisation && d.localisation !== 'none' ? `located by ${d.localisation}` : undefined} />
          <Stat
            label="PCS / threshold"
            value={d ? `${num(d.pcs, 2)} / ${num(d.effective_threshold, 2)}` : '-'}
            hint={d ? `base ${num(d.base_threshold, 2)}` : undefined}
          />
          <Stat label="Hybrid risk" value={d ? num(d.risk, 2) : '-'} hint="attack decision at 0.50" />
          <Stat
            label="Fingerprint failures"
            value={d ? d.crypto_mismatch_count : '-'}
            valueClass={d?.crypto_mismatch_count ? 'text-pink-300' : 'text-slate-100'}
            hint="of 14 buses"
          />
          <Stat label="Vigilance" value={d ? num(d.vigilance, 2) : '-'} hint="recent-alert memory" />
        </div>

        {/* Grid + side panels */}
        <div className="grid gap-4 xl:grid-cols-3">
          <Card
            title="IEEE 14-bus grid"
            subtitle="Red = suspicious, amber = isolated and substituted"
            className="xl:col-span-2"
          >
            <GridFlow grid={grid} buses={latest?.buses} />
          </Card>
          <div className="space-y-4">
            <MitigationPanel latest={latest} />
            <AlertFeed alerts={alerts} />
          </div>
        </div>

        {/* Charts */}
        <div className="grid gap-4 lg:grid-cols-3">
          <Card title="Physical Consistency Score" subtitle="Red dots mark attack decisions">
            <PcsTimeline history={history} />
          </Card>
          <Card title="Hybrid risk and fingerprint failures">
            <RiskTimeline history={history} />
          </Card>
          <Card title="Per-bus voltage z-scores" subtitle="Latest snapshot; guide lines at +/- 3">
            <ZScoreBars buses={latest?.buses} />
          </Card>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <LivePerformance live={live} />
          <LeakagePanel leakage={leakage} latest={latest} />
        </div>

        <EvaluationPanel evaluation={evaluation} loading={evaluating} onRun={runEvaluation} />

        <footer className="pb-6 text-center text-xs text-slate-600">
          Simulated telemetry only. Results do not establish real-world deployment readiness.
        </footer>
      </div>
    </div>
  )
}

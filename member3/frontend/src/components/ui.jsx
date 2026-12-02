import React from 'react'

export const LEVEL_STYLES = {
  NORMAL: { text: 'text-emerald-400', bg: 'bg-emerald-500/15', ring: 'ring-emerald-500/40', hex: '#34d399' },
  WARNING: { text: 'text-yellow-300', bg: 'bg-yellow-500/15', ring: 'ring-yellow-500/40', hex: '#fde047' },
  ALERT: { text: 'text-orange-400', bg: 'bg-orange-500/15', ring: 'ring-orange-500/40', hex: '#fb923c' },
  CRITICAL: { text: 'text-red-400', bg: 'bg-red-500/15', ring: 'ring-red-500/40', hex: '#f87171' },
}

export function levelStyle(level) {
  return LEVEL_STYLES[level] ?? LEVEL_STYLES.NORMAL
}

export function Card({ title, subtitle, right, children, className = '' }) {
  return (
    <section className={`rounded-xl border border-slate-800 bg-slate-900 p-4 ${className}`}>
      {(title || right) && (
        <header className="mb-3 flex items-start justify-between gap-3">
          <div>
            {title && <h2 className="text-sm font-semibold text-slate-100">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, hint, valueClass = 'text-slate-100' }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
      <div className="text-xs uppercase tracking-wide text-slate-400">{label}</div>
      <div className={`mt-1 text-2xl font-semibold ${valueClass}`}>{value}</div>
      {hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}
    </div>
  )
}

export function Pill({ children, className = '' }) {
  return (
    <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${className}`}>
      {children}
    </span>
  )
}

export const pct = (x, digits = 1) =>
  x === null || x === undefined ? '-' : `${(x * 100).toFixed(digits)}%`

export const num = (x, digits = 3) =>
  x === null || x === undefined ? '-' : Number(x).toFixed(digits)

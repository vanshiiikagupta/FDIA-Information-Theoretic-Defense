// Thin client for the FastAPI backend. In dev, Vite proxies /api to port 8000.
const BASE = import.meta.env.VITE_API_URL ?? ''

async function request(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = await response.json()
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
      }
    } catch {
      /* body was not JSON */
    }
    throw new Error(`${response.status}: ${detail}`)
  }
  return response.json()
}

export const api = {
  health: () => request('/api/health'),
  config: () => request('/api/config'),
  grid: () => request('/api/grid'),
  step: (body = {}) => request('/api/step', { method: 'POST', body: JSON.stringify(body) }),
  live: () => request('/api/metrics/live'),
  leakage: () => request('/api/leakage'),
  evaluation: (n = 600) => request(`/api/evaluation?n_scenarios=${n}`),
  settings: (attackProbability) =>
    request('/api/settings', {
      method: 'POST',
      body: JSON.stringify({ attack_probability: attackProbability }),
    }),
  reset: () => request('/api/reset', { method: 'POST' }),
}

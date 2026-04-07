/**
 * Exponential Regression — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Method: log-linearization — fit log(y) = log(a) + x·log(b) via OLS,
 * then recover a = exp(intercept), b = exp(slope).
 *
 * Visualises:
 *   1. Raw scatter (original y scale)
 *   2. Fitted exponential curve
 *   3. Residual lines (original scale)
 *   4. Log-space inset: scatter of (x, log(y)) + linear fit
 *   5. Excluded (negative/zero y) points flagged
 *   6. R² in log-space + estimated a, b
 *
 * params: { noise_level, sample_size, x_range_max, base }
 * caseData: one entry from exponential.json
 */

export async function compute(pyodide, params, caseData) {
  const { noise_level, sample_size, x_range_max, base } = params
  const { type, params: dp } = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp, noise_level, sample_size, x_range_max, base)

  const code = `
import numpy as np
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

# ── Log-linearization fit ──────────────────────────────────────
# Exclude non-positive y
valid = y > 0
n_excluded = int((~valid).sum())
X_v = X[valid]
y_v = y[valid]

log_y = np.log(y_v)
# OLS on (X_v, log_y)
coeffs = np.polyfit(X_v, log_y, 1)   # [slope, intercept]
log_b_est = float(coeffs[0])
log_a_est = float(coeffs[1])
a_est = float(np.exp(log_a_est))
b_est = float(np.exp(log_b_est))

# ── Fitted curve (extended to x_range_max for extrapolation cases) ──
x_lo = float(X.min())
x_hi = max(float(X.max()), float(${x_range_max}))
x_curve = np.linspace(x_lo, x_hi, 300)
y_curve  = a_est * np.exp(log_b_est * x_curve)

# ── Residuals (original scale) ────────────────────────────────
y_pred_v = a_est * np.exp(log_b_est * X_v)
res_x, res_y = [], []
for xi, yi, ypi in zip(X_v.tolist(), y_v.tolist(), y_pred_v.tolist()):
    res_x += [xi, xi, None]
    res_y += [yi, ypi, None]

# ── R² in log-space ────────────────────────────────────────────
log_pred = log_a_est + log_b_est * X_v
ss_res   = float(np.sum((log_y - log_pred) ** 2))
ss_tot   = float(np.sum((log_y - log_y.mean()) ** 2))
r2_log   = float(1 - ss_res / ss_tot) if ss_tot > 0 else 1.0

# ── Excluded points ────────────────────────────────────────────
X_excl = X[~valid].tolist()
y_excl = y[~valid].tolist()

result = json.dumps({
    "scatter":    {"x": X.tolist(), "y": y.tolist()},
    "scatter_v":  {"x": X_v.tolist(), "y": y_v.tolist()},
    "log_scatter":{"x": X_v.tolist(), "y": log_y.tolist()},
    "log_fit":    {"x": [x_lo, x_hi],
                   "y": [log_a_est + log_b_est * x_lo, log_a_est + log_b_est * x_hi]},
    "curve":      {"x": x_curve.tolist(), "y": y_curve.tolist()},
    "resid":      {"x": res_x, "y": res_y},
    "excl":       {"x": X_excl, "y": y_excl},
    "a_est":      a_est,
    "b_est":      b_est,
    "r2_log":     r2_log,
    "n_excl":     n_excluded,
    "n_fit":      int(valid.sum())
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { scatter, log_scatter, log_fit, curve, resid, excl, a_est, b_est, r2_log, n_excl, n_fit } = JSON.parse(raw)

  const data = [
    // Residual segments
    {
      type: 'scatter',
      mode: 'lines',
      name: 'Residuals',
      x: resid.x,
      y: resid.y,
      line: { color: 'rgba(239,68,68,0.3)', width: 1 },
      connectgaps: false,
      showlegend: true,
    },
    // Raw data
    {
      type: 'scatter',
      mode: 'markers',
      name: 'Data',
      x: scatter.x,
      y: scatter.y,
      marker: { color: '#6c63ff', size: 7, opacity: 0.75, line: { width: 0 } },
    },
    // Fitted curve
    {
      type: 'scatter',
      mode: 'lines',
      name: `ŷ = ${a_est.toFixed(2)} × ${b_est.toFixed(3)}^x`,
      x: curve.x,
      y: curve.y,
      line: { color: '#f59e0b', width: 2.5 },
    },
  ]

  // Excluded points (negative y — can't take log)
  if (excl.x.length > 0) {
    data.push({
      type: 'scatter',
      mode: 'markers',
      name: `Excluded (y≤0): ${excl.x.length}`,
      x: excl.x,
      y: excl.y,
      marker: { color: '#ef4444', size: 9, symbol: 'x', line: { width: 2 } },
    })
  }

  // Log-space inset traces (x2/y2 axes)
  data.push({
    type: 'scatter',
    mode: 'markers',
    name: 'log(y) scatter',
    x: log_scatter.x,
    y: log_scatter.y,
    xaxis: 'x2',
    yaxis: 'y2',
    marker: { color: '#6c63ff', size: 5, opacity: 0.6 },
    showlegend: false,
  })
  data.push({
    type: 'scatter',
    mode: 'lines',
    name: 'log-linear fit',
    x: log_fit.x,
    y: log_fit.y,
    xaxis: 'x2',
    yaxis: 'y2',
    line: { color: '#f59e0b', width: 2 },
    showlegend: false,
  })

  const exclNote = n_excl > 0 ? ` · excl ${n_excl} (y≤0)` : ''
  const bSign = b_est >= 1 ? 'growth' : 'decay'

  const layout = {
    title: {
      text: `Exp Reg · â=${a_est.toFixed(2)}, b̂=${b_est.toFixed(3)} (${bSign}) · R²(log)=${r2_log.toFixed(3)}${exclNote}`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01,
      xanchor: 'left',
    },
    showlegend: true,
    xaxis:  { title: { text: 'X', standoff: 8 }, domain: [0, 0.60] },
    yaxis:  { title: { text: 'y', standoff: 8 } },
    xaxis2: { title: { text: 'X (log-space)', font: { size: 10 }, standoff: 4 }, domain: [0.66, 1.0], anchor: 'y2' },
    yaxis2: { title: { text: 'log(y)', font: { size: 10 }, standoff: 4 }, anchor: 'x2', side: 'right' },
  }

  return { data, layout, a_est, b_est, r2_log }
}

// ── Dataset snippet factory ────────────────────────────────────

function buildDatasetSnippet(type, p, noise_level, sample_size, x_range_max, base) {
  const n     = Math.round(sample_size)
  const noise = parseFloat(noise_level)
  const b     = parseFloat(base)
  const xmax  = parseFloat(x_range_max)
  const xlo   = p.x_range ? p.x_range[0] : 0
  // For extrapolation case, training data stays in original range
  const xhi_data = p.x_range ? p.x_range[1] : xmax

  switch (type) {
    case 'exponential': {
      const a = p.a || 1.0
      return `
X = np.linspace(${xlo}, ${xhi_data}, ${n})
y = ${a} * (${b} ** X) * np.exp(np.random.randn(${n}) * ${noise})
`
    }
    case 'exponential_additive_noise': {
      const a = p.a || 1.0
      return `
X = np.linspace(${xlo}, ${xhi_data}, ${n})
y_true = ${a} * (${b} ** X)
y = y_true + np.random.randn(${n}) * ${noise}
`
    }
    case 'exponential_outlier': {
      const a = p.a || 1.0
      const nOutliers = p.n_outliers || 3
      const scale     = p.outlier_scale || 10.0
      return `
n_in  = ${n}
X_in  = np.linspace(${xlo}, ${xhi_data}, n_in)
y_in  = ${a} * (${b} ** X_in) * np.exp(np.random.randn(n_in) * ${noise})
x_out = np.random.uniform(${xlo}, ${xhi_data / 2}, ${nOutliers})
y_out = ${a} * (${b} ** x_out) * ${scale} + np.random.randn(${nOutliers}) * 0.1
X = np.concatenate([X_in, x_out])
y = np.concatenate([y_in, y_out])
idx = np.argsort(X)
X, y = X[idx], y[idx]
`
    }
    case 'exponential_outlier_decay': {
      const a = p.a || 8.0
      const nOutliers = p.n_outliers || 4
      return `
n_in  = ${n}
X_in  = np.linspace(${xlo}, ${xhi_data}, n_in)
y_in  = ${a} * (${b} ** X_in) * np.exp(np.random.randn(n_in) * ${noise})
# Outliers near y=0 (extreme in log-space)
x_out = np.random.uniform(${xhi_data * 0.6}, ${xhi_data}, ${nOutliers})
y_out = np.random.uniform(0.001, 0.05, ${nOutliers})
X = np.concatenate([X_in, x_out])
y = np.concatenate([y_in, y_out])
idx = np.argsort(X)
X, y = X[idx], y[idx]
`
    }
    default:
      return `
X = np.linspace(0, 5, ${n})
y = 1.0 * (1.5 ** X) * np.exp(np.random.randn(${n}) * ${noise})
`
  }
}

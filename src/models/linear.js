/**
 * Linear Regression — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Visualises:
 *   1. Scatter: raw data points
 *   2. Fitted curve (polynomial degree 1–9, Ridge regularized)
 *   3. Residual lines (vertical from each point to the curve)
 *   4. R² annotation
 *
 * params: { polynomial_degree, noise_level, sample_size, regularization }
 * caseData: one entry from linear.json
 */

export async function compute(pyodide, params, caseData) {
  const { polynomial_degree, noise_level, sample_size, regularization } = params
  const { type, params: dp } = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp, noise_level, sample_size)

  const code = `
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

# ── Fit polynomial + Ridge ─────────────────────────────────────
degree  = max(1, min(${polynomial_degree}, 9))
alpha   = max(0.0, float(${regularization}))

model = Pipeline([
    ("poly",  PolynomialFeatures(degree=degree, include_bias=True)),
    ("ridge", Ridge(alpha=alpha))
])
model.fit(X.reshape(-1, 1), y)

# ── Prediction curve ───────────────────────────────────────────
x_curve = np.linspace(X.min() - 0.3, X.max() + 0.3, 300)
y_curve = model.predict(x_curve.reshape(-1, 1))

# ── Residuals ──────────────────────────────────────────────────
y_pred   = model.predict(X.reshape(-1, 1))
residuals = (y - y_pred).tolist()
r2        = float(r2_score(y, y_pred))

# Residual line segments: pairs [x, x, None] / [y, y_pred, None]
res_x, res_y = [], []
for xi, yi, ypi in zip(X.tolist(), y.tolist(), y_pred.tolist()):
    res_x += [xi, xi, None]
    res_y += [yi, ypi, None]

result = json.dumps({
    "scatter": {"x": X.tolist(), "y": y.tolist()},
    "curve":   {"x": x_curve.tolist(), "y": y_curve.tolist()},
    "resid":   {"x": res_x, "y": res_y},
    "r2":      r2,
    "n":       len(X)
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { scatter, curve, resid, r2, n } = JSON.parse(raw)

  const data = [
    // Residual segments (behind everything)
    {
      type: 'scatter',
      mode: 'lines',
      name: 'Residuals',
      x: resid.x,
      y: resid.y,
      line: { color: 'rgba(239,68,68,0.35)', width: 1 },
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
      marker: { color: '#6c63ff', size: 7, opacity: 0.8, line: { width: 0 } },
    },
    // Fitted curve
    {
      type: 'scatter',
      mode: 'lines',
      name: `Degree ${polynomial_degree} fit`,
      x: curve.x,
      y: curve.y,
      line: { color: '#f59e0b', width: 2.5 },
    },
  ]

  const r2Label = r2 >= 0 ? r2.toFixed(3) : `${r2.toFixed(3)} (overfit)`
  const alphaLabel = regularization > 0 ? ` · α=${regularization}` : ''

  const layout = {
    title: {
      text: `Linear Reg · degree=${polynomial_degree}${alphaLabel} · R²=${r2Label} · n=${n}`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01,
      xanchor: 'left',
    },
    showlegend: true,
    xaxis: { title: { text: 'X', standoff: 8 } },
    yaxis: { title: { text: 'y', standoff: 8 } },
  }

  return { data, layout, r2 }
}

// ── Dataset snippet factory ────────────────────────────────────

function buildDatasetSnippet(type, p, noise_level, sample_size) {
  const n = Math.round(sample_size)
  const noise = parseFloat(noise_level)

  switch (type) {
    case 'linear': {
      return `
X = np.linspace(-5, 5, ${n})
y = ${p.slope} * X + ${p.intercept} + np.random.randn(${n}) * ${noise}
`
    }
    case 'polynomial': {
      const xlo = p.x_range[0]
      const xhi = p.x_range[1]
      const coeffStr = JSON.stringify(p.coefficients)
      return `
X = np.linspace(${xlo}, ${xhi}, ${n})
coeffs = ${coeffStr}
y_true = sum(c * X**i for i, c in enumerate(coeffs))
y = y_true + np.random.randn(${n}) * ${noise}
`
    }
    case 'outlier': {
      const nOutliers = p.n_outliers || 5
      const scale     = p.outlier_scale || 6.0
      return `
n_in  = ${n}
X_in  = np.linspace(-5, 5, n_in)
y_in  = ${p.slope} * X_in + ${p.intercept} + np.random.randn(n_in) * ${noise}
# Outlier cluster far from the trend
x_out = np.random.uniform(0, 2, ${nOutliers})
y_out = ${p.slope} * x_out + ${p.intercept} + np.random.randn(${nOutliers}) * 0.3 + ${scale}
X = np.concatenate([X_in, x_out])
y = np.concatenate([y_in, y_out])
idx = np.argsort(X)
X, y = X[idx], y[idx]
`
    }
    case 'sinusoidal': {
      const xlo = p.x_range[0]
      const xhi = p.x_range[1]
      return `
X = np.linspace(${xlo}, ${xhi}, ${n})
y = ${p.amplitude} * np.sin(${p.frequency} * X) + np.random.randn(${n}) * ${noise}
`
    }
    default:
      return `
X = np.linspace(-5, 5, ${n})
y = 2 * X + np.random.randn(${n}) * ${noise}
`
  }
}

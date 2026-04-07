/**
 * Logistic Regression — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Visualises:
 *   1. Decision boundary heatmap (probability of class 1, or argmax for multi-class)
 *   2. Probability contour at 0.5 (the decision boundary line)
 *   3. Training data scatter (per class)
 *   4. Sigmoid probability curve (1D projection onto decision axis) — shown as a separate trace group
 *
 * params: { C, max_iter, noise }
 * caseData: one entry from logistic.json
 */

const CLASS_COLORS = ['#6c63ff', '#f59e0b', '#10b981', '#ef4444', '#3b82f6', '#ec4899']
const CLASS_FILLS  = [
  'rgba(108,99,255,0.15)', 'rgba(245,158,11,0.15)', 'rgba(16,185,129,0.15)',
  'rgba(239,68,68,0.15)',  'rgba(59,130,246,0.15)', 'rgba(236,72,153,0.15)',
]

export async function compute(pyodide, params, caseData) {
  const { C, max_iter, noise } = params
  const { type, params: dp }   = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp, noise)

  const code = `
import numpy as np
from sklearn.linear_model import LogisticRegression
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

n_classes = int(np.max(y) + 1)

# ── Fit logistic regression ───────────────────────────────────
C_val = max(0.001, float(${C}))
clf   = LogisticRegression(C=C_val, max_iter=int(${max_iter}), solver='lbfgs',
                            multi_class='ovr')
clf.fit(X, y)

# ── Boundary heatmap (50×50 mesh) ────────────────────────────
pad  = 0.8
x_lo, x_hi = X[:, 0].min() - pad, X[:, 0].max() + pad
y_lo, y_hi = X[:, 1].min() - pad, X[:, 1].max() + pad
grid_n = 50
gx = np.linspace(x_lo, x_hi, grid_n)
gy = np.linspace(y_lo, y_hi, grid_n)
Gx, Gy = np.meshgrid(gx, gy)
mesh = np.column_stack([Gx.ravel(), Gy.ravel()])

Z = clf.predict(mesh).reshape(grid_n, grid_n)

# Probability of class 1 (binary) or max class probability (multi)
if n_classes == 2:
    P = clf.predict_proba(mesh)[:, 1].reshape(grid_n, grid_n)
else:
    P = clf.predict_proba(mesh).max(axis=1).reshape(grid_n, grid_n)

# ── Sigmoid / probability curve (binary only) ─────────────────
if n_classes == 2:
    coef = clf.coef_[0]
    bias = clf.intercept_[0]
    proj = X @ coef + bias
    proj_grid = np.linspace(proj.min() - 0.5, proj.max() + 0.5, 200)
    sigmoid   = 1 / (1 + np.exp(-proj_grid))
    sigmoid_data = {"proj": proj.tolist(), "proj_grid": proj_grid.tolist(),
                    "sigmoid": sigmoid.tolist(), "labels": y.tolist()}
else:
    sigmoid_data = None

# ── Training accuracy ─────────────────────────────────────────
acc = float(np.mean(clf.predict(X) == y))

# ── Per-class scatter ──────────────────────────────────────────
class_pts = []
for c in range(n_classes):
    mask = y == c
    class_pts.append({"x": X[mask, 0].tolist(), "y": X[mask, 1].tolist()})

result = json.dumps({
    "mesh":         {"z": Z.tolist(), "x": gx.tolist(), "y": gy.tolist()},
    "prob":         {"z": P.tolist()},
    "class_pts":    class_pts,
    "n_classes":    n_classes,
    "acc":          acc,
    "sigmoid":      sigmoid_data,
    "converged":    bool(clf.n_iter_[0] < int(${max_iter}))
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { mesh, class_pts, n_classes, acc, sigmoid, converged } = JSON.parse(raw)

  const data = []

  // ── 1. Decision region per class (heatmap mask) ───────────────
  for (let c = 0; c < n_classes; c++) {
    const z_mask = mesh.z.map(row => row.map(val => (val === c ? 1 : null)))
    data.push({
      type: 'heatmap',
      x: mesh.x,
      y: mesh.y,
      z: z_mask,
      colorscale: [[0, CLASS_FILLS[c % CLASS_FILLS.length]], [1, CLASS_FILLS[c % CLASS_FILLS.length]]],
      showscale: false,
      hoverinfo: 'skip',
      zmin: 0,
      zmax: 1,
    })
  }

  // ── 2. Training scatter per class ─────────────────────────────
  class_pts.forEach((pts, c) => {
    data.push({
      type: 'scatter',
      mode: 'markers',
      name: `Class ${c}`,
      x: pts.x,
      y: pts.y,
      marker: {
        color: CLASS_COLORS[c % CLASS_COLORS.length],
        size: 7,
        opacity: 0.8,
        line: { width: 0 },
      },
    })
  })

  // ── 3. Sigmoid inset trace (shown as annotation-style line) ───
  // We embed a normalised sigmoid on a secondary axis using xaxis2/yaxis2
  if (sigmoid && n_classes === 2) {
    // Project training points onto decision axis
    const sigLabels = sigmoid.labels
    // Rug marks for projected points
    const rug_x = sigmoid.proj
    const rug_y = rug_x.map((_, i) => (sigLabels[i] === 1 ? 1.05 : -0.05))

    data.push({
      type: 'scatter',
      mode: 'lines',
      name: 'Sigmoid P(class=1)',
      x: sigmoid.proj_grid,
      y: sigmoid.sigmoid,
      xaxis: 'x2',
      yaxis: 'y2',
      line: { color: '#f59e0b', width: 2 },
    })
    data.push({
      type: 'scatter',
      mode: 'markers',
      name: 'Projected pts',
      x: rug_x,
      y: rug_y,
      xaxis: 'x2',
      yaxis: 'y2',
      showlegend: false,
      marker: {
        color: sigLabels.map(l => CLASS_COLORS[l]),
        size: 5,
        opacity: 0.5,
        symbol: 'line-ns',
        line: { width: 1.5, color: sigLabels.map(l => CLASS_COLORS[l]) },
      },
    })
    // 0.5 threshold line
    data.push({
      type: 'scatter',
      mode: 'lines',
      name: 'P=0.5 threshold',
      x: [sigmoid.proj_grid[0], sigmoid.proj_grid[sigmoid.proj_grid.length - 1]],
      y: [0.5, 0.5],
      xaxis: 'x2',
      yaxis: 'y2',
      line: { color: '#ef4444', width: 1, dash: 'dot' },
      showlegend: false,
    })
  }

  const convergedNote = converged ? '' : ' ⚠ not converged'
  const layout = {
    title: {
      text: `Logistic Reg · C=${C} · Acc=${(acc * 100).toFixed(1)}%${convergedNote}`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01,
      xanchor: 'left',
    },
    showlegend: true,
    xaxis:  { title: { text: 'Feature 1', standoff: 8 }, domain: [0, 0.60] },
    yaxis:  { title: { text: 'Feature 2', standoff: 8 } },
    // Sigmoid inset on right side
    xaxis2: { title: { text: 'Decision axis', standoff: 4, font: { size: 10 } }, domain: [0.66, 1.0], anchor: 'y2' },
    yaxis2: { title: { text: 'P(class=1)', standoff: 4, font: { size: 10 } }, anchor: 'x2', range: [-0.15, 1.15], side: 'right' },
  }

  return { data, layout, accuracy: acc }
}

// ── Dataset snippet factory ────────────────────────────────────

function buildDatasetSnippet(type, p, noise) {
  const noiseVal = parseFloat(noise)
  switch (type) {
    case 'blobs': {
      const centers = JSON.stringify(p.centers)
      return `
from sklearn.datasets import make_blobs
centers = ${centers}
X, y = make_blobs(n_samples=${p.n_samples}, centers=centers, cluster_std=${noiseVal}, random_state=42)
y = y.astype(int)
`
    }
    case 'imbalanced': {
      const centers = JSON.stringify(p.centers)
      return `
blobs = []
for i, (n, c) in enumerate(zip([${p.sizes.join(',')}], ${centers})):
    pts = np.random.randn(n, 2) * ${noiseVal} + np.array(c)
    blobs.append((pts, np.full(n, i, dtype=int)))
X = np.vstack([b[0] for b in blobs])
y = np.concatenate([b[1] for b in blobs])
`
    }
    case 'ring': {
      return `
n_half = ${p.n_samples} // 2
inner  = np.random.randn(n_half, 2) * ${noiseVal}
angles = np.random.uniform(0, 2 * np.pi, n_half)
radii  = np.random.uniform(${p.ring_r_min}, ${p.ring_r_max}, n_half)
outer  = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
X = np.vstack([inner, outer])
y = np.array([0]*n_half + [1]*n_half, dtype=int)
`
    }
    case 'correlated': {
      return `
cov = np.array([[1, ${p.correlation}], [${p.correlation}, 1]])
X0  = np.random.multivariate_normal([-${p.sep / 2}, -${p.sep / 2}], cov, ${Math.floor(p.n_samples / 2)})
X1  = np.random.multivariate_normal([ ${p.sep / 2},  ${p.sep / 2}], cov, ${Math.floor(p.n_samples / 2)})
X0 += np.random.randn(*X0.shape) * ${noiseVal} * 0.5
X1 += np.random.randn(*X1.shape) * ${noiseVal} * 0.5
X = np.vstack([X0, X1])
y = np.array([0]*len(X0) + [1]*len(X1), dtype=int)
`
    }
    default:
      return `
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=120, centers=2, cluster_std=${noiseVal}, random_state=42)
y = y.astype(int)
`
  }
}

/**
 * SVM (Support Vector Machine) — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Visualises:
 *   1. Decision boundary heatmap
 *   2. Margin band (probability ≈ 0.5 ± δ, shaded region)
 *   3. Training data scatter (per class)
 *   4. Support vectors highlighted (large open circles)
 *
 * params: { C, gamma, kernel, noise }
 * caseData: one entry from svm.json
 */

const CLASS_COLORS = ['#6c63ff', '#f59e0b', '#10b981', '#ef4444', '#3b82f6', '#ec4899']
const CLASS_FILLS  = [
  'rgba(108,99,255,0.18)', 'rgba(245,158,11,0.18)', 'rgba(16,185,129,0.18)',
  'rgba(239,68,68,0.18)',  'rgba(59,130,246,0.18)', 'rgba(236,72,153,0.18)',
]

export async function compute(pyodide, params, caseData) {
  const { C, gamma, kernel = 'rbf', noise } = params
  const { type, params: dp } = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp, noise)

  const code = `
import numpy as np
from sklearn.svm import SVC
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

n_classes = int(np.max(y) + 1)

# ── Fit SVM ────────────────────────────────────────────────────
kernel_str = "${kernel}"
clf = SVC(
    C=float(${C}),
    kernel=kernel_str,
    gamma=float(${gamma}),
    degree=3,
    probability=False,
    decision_function_shape='ovr',
    random_state=42
)
clf.fit(X, y)

# ── Decision boundary mesh (60×60) ────────────────────────────
pad = 0.8
x_lo, x_hi = X[:, 0].min() - pad, X[:, 0].max() + pad
y_lo, y_hi = X[:, 1].min() - pad, X[:, 1].max() + pad
grid_n = 60
gx = np.linspace(x_lo, x_hi, grid_n)
gy = np.linspace(y_lo, y_hi, grid_n)
Gx, Gy = np.meshgrid(gx, gy)
mesh_pts = np.column_stack([Gx.ravel(), Gy.ravel()])

Z = clf.predict(mesh_pts).reshape(grid_n, grid_n)

# Decision function values (signed distance from boundary)
df = clf.decision_function(mesh_pts)
if df.ndim == 1:
    df_grid = df.reshape(grid_n, grid_n)
else:
    # Multi-class: use max margin
    df_grid = df.max(axis=1).reshape(grid_n, grid_n)

# Margin band: where |decision function| < 1
margin_mask = (np.abs(df_grid) < 1.0).tolist()

# ── Support vectors ────────────────────────────────────────────
sv = clf.support_vectors_
sv_labels = y[clf.support_]

sv_per_class = []
for c in range(n_classes):
    mask = sv_labels == c
    sv_per_class.append({
        "x": sv[mask, 0].tolist(),
        "y": sv[mask, 1].tolist()
    })

n_sv = int(len(sv))
acc  = float(np.mean(clf.predict(X) == y))

# ── Per-class scatter ──────────────────────────────────────────
class_pts = []
for c in range(n_classes):
    mask = y == c
    class_pts.append({"x": X[mask, 0].tolist(), "y": X[mask, 1].tolist()})

result = json.dumps({
    "mesh":        {"z": Z.tolist(), "x": gx.tolist(), "y": gy.tolist()},
    "margin_mask": margin_mask,
    "class_pts":   class_pts,
    "sv_per_class": sv_per_class,
    "n_classes":   n_classes,
    "n_sv":        n_sv,
    "acc":         acc,
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { mesh, margin_mask, class_pts, sv_per_class, n_classes, n_sv, acc } = JSON.parse(raw)

  const data = []

  // ── 1. Decision boundary per class ───────────────────────────
  for (let c = 0; c < n_classes; c++) {
    const z_mask = mesh.z.map(row => row.map(v => (v === c ? 1 : null)))
    data.push({
      type: 'heatmap',
      x: mesh.x, y: mesh.y, z: z_mask,
      colorscale: [[0, CLASS_FILLS[c % CLASS_FILLS.length]], [1, CLASS_FILLS[c % CLASS_FILLS.length]]],
      showscale: false, hoverinfo: 'skip', zmin: 0, zmax: 1,
    })
  }

  // ── 2. Margin band (white/transparent overlay) ────────────────
  const marginZ = margin_mask.map(row => row.map(v => (v ? 1 : null)))
  data.push({
    type: 'heatmap',
    x: mesh.x, y: mesh.y, z: marginZ,
    colorscale: [[0, 'rgba(255,255,255,0.22)'], [1, 'rgba(255,255,255,0.22)']],
    showscale: false, hoverinfo: 'skip', zmin: 0, zmax: 1,
    name: 'Margin band',
  })

  // ── 3. Training scatter per class ─────────────────────────────
  class_pts.forEach((pts, c) => {
    data.push({
      type: 'scatter', mode: 'markers',
      name: `Class ${c}`,
      x: pts.x, y: pts.y,
      marker: { color: CLASS_COLORS[c % CLASS_COLORS.length], size: 7, opacity: 0.75, line: { width: 0 } },
    })
  })

  // ── 4. Support vectors ────────────────────────────────────────
  sv_per_class.forEach((sv, c) => {
    if (sv.x.length === 0) return
    data.push({
      type: 'scatter', mode: 'markers',
      name: `SVs (Class ${c})`,
      x: sv.x, y: sv.y,
      marker: {
        symbol: 'circle-open', size: 14,
        color: CLASS_COLORS[c % CLASS_COLORS.length],
        line: { width: 2.5, color: CLASS_COLORS[c % CLASS_COLORS.length] },
      },
    })
  })

  const kernelLabel = kernel.toUpperCase()
  const layout = {
    title: {
      text: `SVM · ${kernelLabel} · C=${C} · γ=${gamma} · acc=${(acc * 100).toFixed(1)}% · ${n_sv} SVs`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01, xanchor: 'left',
    },
    showlegend: true,
    xaxis: { title: { text: 'Feature 1', standoff: 8 } },
    yaxis: { title: { text: 'Feature 2', standoff: 8 } },
  }

  return { data, layout, nSupportVectors: n_sv, accuracy: acc }
}

// ── Dataset snippet factory ────────────────────────────────────

function buildDatasetSnippet(type, p, noise) {
  const noiseVal = parseFloat(noise)
  switch (type) {
    case 'blobs': {
      const centers = JSON.stringify(p.centers)
      return `
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=${p.n_samples}, centers=${centers}, cluster_std=${noiseVal}, random_state=42)
y = y.astype(int)
`
    }
    case 'xor': {
      return `
n4=${p.n_samples}//4
pts,labels=[],[]
for cx,cy,lbl in [(-2,-2,0),(2,2,0),(2,-2,1),(-2,2,1)]:
    pts.append(np.random.randn(n4,2)*${noiseVal}+np.array([cx,cy]))
    labels.append(np.full(n4,lbl,dtype=int))
X=np.vstack(pts); y=np.concatenate(labels)
`
    }
    case 'ring': {
      return `
n_half=${p.n_samples}//2
inner=np.random.randn(n_half,2)*${noiseVal}
angles=np.random.uniform(0,2*np.pi,n_half)
radii=np.random.uniform(${p.ring_r_min},${p.ring_r_max},n_half)
outer=np.column_stack([radii*np.cos(angles),radii*np.sin(angles)])
X=np.vstack([inner,outer]); y=np.array([0]*n_half+[1]*n_half,dtype=int)
`
    }
    default:
      return `
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=120, centers=2, cluster_std=1.0, random_state=42)
y = y.astype(int)
`
  }
}

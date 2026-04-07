/**
 * Gradient Boosting — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Visualises:
 *   1. Decision boundary heatmap (left panel)
 *   2. Training scatter per class
 *   3. Per-round contribution bar chart (right panel, x2/y2) —
 *      shows how much each boosting round improved the training loss
 *   4. Cumulative accuracy curve (x3/y3) — accuracy vs round
 *
 * params: { n_estimators, learning_rate, max_depth, subsample }
 * caseData: one entry from gradientBoosting.json
 */

const CLASS_COLORS = ['#6c63ff', '#f59e0b', '#10b981', '#ef4444', '#3b82f6', '#ec4899']
const CLASS_FILLS  = [
  'rgba(108,99,255,0.18)', 'rgba(245,158,11,0.18)', 'rgba(16,185,129,0.18)',
  'rgba(239,68,68,0.18)',  'rgba(59,130,246,0.18)', 'rgba(236,72,153,0.18)',
]

export async function compute(pyodide, params, caseData) {
  const { n_estimators, learning_rate, max_depth, subsample } = params
  const { type, params: dp } = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp)

  const code = `
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

n_classes = int(np.max(y) + 1)

# ── Fit Gradient Boosting ─────────────────────────────────────
clf = GradientBoostingClassifier(
    n_estimators=int(${n_estimators}),
    learning_rate=float(${learning_rate}),
    max_depth=int(${max_depth}),
    subsample=float(${subsample}),
    random_state=42
)
clf.fit(X, y)

# ── Decision boundary mesh (50×50) ────────────────────────────
pad = 0.8
x_lo, x_hi = X[:, 0].min() - pad, X[:, 0].max() + pad
y_lo, y_hi = X[:, 1].min() - pad, X[:, 1].max() + pad
grid_n = 50
gx = np.linspace(x_lo, x_hi, grid_n)
gy = np.linspace(y_lo, y_hi, grid_n)
Gx, Gy = np.meshgrid(gx, gy)
mesh_pts = np.column_stack([Gx.ravel(), Gy.ravel()])
Z = clf.predict(mesh_pts).reshape(grid_n, grid_n)

# ── Training accuracy ─────────────────────────────────────────
acc = float(np.mean(clf.predict(X) == y))

# ── Staged accuracy curve (accuracy at each round) ────────────
staged_accs = [
    float(np.mean(stage_pred == y))
    for stage_pred in clf.staged_predict(X)
]
rounds = list(range(1, len(staged_accs) + 1))

# ── Per-round train loss improvement ──────────────────────────
# Use staged deviance (train_score_ is deviance per estimator)
train_scores = clf.train_score_.tolist()   # lower = better (deviance)
# Convert to improvement: how much each round reduced loss
improvements = []
for i in range(len(train_scores)):
    if i == 0:
        improvements.append(float(abs(train_scores[0])))
    else:
        improvements.append(float(max(0.0, train_scores[i-1] - train_scores[i])))

# Only show up to n_estimators rounds
improvements = improvements[:int(${n_estimators})]
rounds_contrib = list(range(1, len(improvements) + 1))

# ── Per-class scatter ──────────────────────────────────────────
class_pts = []
for c in range(n_classes):
    mask = y == c
    class_pts.append({"x": X[mask, 0].tolist(), "y": X[mask, 1].tolist()})

result = json.dumps({
    "mesh":         {"z": Z.tolist(), "x": gx.tolist(), "y": gy.tolist()},
    "class_pts":    class_pts,
    "n_classes":    n_classes,
    "acc":          acc,
    "staged_accs":  staged_accs,
    "rounds":       rounds,
    "improvements": improvements,
    "rounds_contrib": rounds_contrib,
    "n_estimators": int(${n_estimators}),
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { mesh, class_pts, n_classes, acc, staged_accs, rounds, improvements, rounds_contrib } = JSON.parse(raw)

  const data = []

  // ── BOUNDARY HEATMAP (left, x/y) ─────────────────────────────
  for (let c = 0; c < n_classes; c++) {
    const z_mask = mesh.z.map(row => row.map(v => (v === c ? 1 : null)))
    data.push({
      type: 'heatmap',
      x: mesh.x, y: mesh.y, z: z_mask,
      colorscale: [[0, CLASS_FILLS[c % CLASS_FILLS.length]], [1, CLASS_FILLS[c % CLASS_FILLS.length]]],
      showscale: false, hoverinfo: 'skip', zmin: 0, zmax: 1,
      xaxis: 'x', yaxis: 'y',
    })
  }

  class_pts.forEach((pts, c) => {
    data.push({
      type: 'scatter', mode: 'markers',
      name: `Class ${c}`,
      x: pts.x, y: pts.y,
      xaxis: 'x', yaxis: 'y',
      marker: { color: CLASS_COLORS[c % CLASS_COLORS.length], size: 7, opacity: 0.75, line: { width: 0 } },
    })
  })

  // ── CONTRIBUTION BARS (right top, x2/y2) ─────────────────────
  // Colour bars by magnitude — largest contribution = brightest
  const maxImp = Math.max(...improvements, 0.001)
  const barColors = improvements.map(v => {
    const alpha = 0.3 + 0.7 * (v / maxImp)
    return `rgba(99,102,241,${alpha.toFixed(2)})`
  })

  data.push({
    type: 'bar',
    name: 'Round contribution',
    x: rounds_contrib,
    y: improvements,
    xaxis: 'x2', yaxis: 'y2',
    marker: { color: barColors },
    hovertemplate: 'Round %{x}: Δloss=%{y:.4f}<extra></extra>',
  })

  // ── CUMULATIVE ACCURACY CURVE (right bottom, x3/y3) ──────────
  data.push({
    type: 'scatter', mode: 'lines',
    name: 'Train accuracy',
    x: rounds,
    y: staged_accs,
    xaxis: 'x3', yaxis: 'y3',
    line: { color: '#10b981', width: 2 },
    hovertemplate: 'Round %{x}: acc=%{y:.3f}<extra></extra>',
  })

  // Current round marker
  data.push({
    type: 'scatter', mode: 'markers',
    name: `Final (${n_estimators} rounds)`,
    x: [rounds[rounds.length - 1]],
    y: [staged_accs[staged_accs.length - 1]],
    xaxis: 'x3', yaxis: 'y3',
    showlegend: false,
    marker: { color: '#f59e0b', size: 10, symbol: 'circle' },
  })

  const layout = {
    title: {
      text: `Gradient Boosting · ${n_estimators} rounds · LR=${learning_rate} · depth=${max_depth} · acc=${(acc * 100).toFixed(1)}%`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01, xanchor: 'left',
    },
    showlegend: true,
    // Left panel — boundary
    xaxis:  { title: { text: 'Feature 1', standoff: 8 }, domain: [0, 0.50] },
    yaxis:  { title: { text: 'Feature 2', standoff: 8 } },
    // Top-right — contribution bars
    xaxis2: { domain: [0.55, 1.0], anchor: 'y2', title: { text: 'Boosting round', font: { size: 10 } } },
    yaxis2: { domain: [0.50, 1.0], anchor: 'x2', title: { text: 'Loss reduction', font: { size: 10 } } },
    // Bottom-right — accuracy curve
    xaxis3: { domain: [0.55, 1.0], anchor: 'y3', title: { text: 'Round', font: { size: 10 } } },
    yaxis3: { domain: [0.0, 0.45], anchor: 'x3', title: { text: 'Train acc', font: { size: 10 } }, range: [0, 1.05] },
    bargap: 0.05,
  }

  return { data, layout, accuracy: acc }
}

// ── Dataset snippet factory ────────────────────────────────────

function buildDatasetSnippet(type, p) {
  switch (type) {
    case 'blobs': {
      const centers = JSON.stringify(p.centers)
      return `
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=${p.n_samples}, centers=${centers}, cluster_std=${p.std}, random_state=42)
y = y.astype(int)
`
    }
    case 'xor': {
      return `
n4=${p.n_samples}//4
pts,labels=[],[]
for cx,cy,lbl in [(-2,-2,0),(2,2,0),(2,-2,1),(-2,2,1)]:
    pts.append(np.random.randn(n4,2)*${p.std}+np.array([cx,cy]))
    labels.append(np.full(n4,lbl,dtype=int))
X=np.vstack(pts); y=np.concatenate(labels)
`
    }
    case 'imbalanced': {
      const centers = JSON.stringify(p.centers)
      return `
blobs=[]
for i,(n,c) in enumerate(zip([${p.sizes.join(',')}],${centers})):
    pts=np.random.randn(n,2)*${p.std}+np.array(c)
    blobs.append((pts,np.full(n,i,dtype=int)))
X=np.vstack([b[0] for b in blobs]); y=np.concatenate([b[1] for b in blobs])
`
    }
    case 'ring': {
      return `
n_half=${p.n_samples}//2
inner=np.random.randn(n_half,2)*${p.inner_std}
angles=np.random.uniform(0,2*np.pi,n_half)
radii=np.random.uniform(${p.ring_r_min},${p.ring_r_max},n_half)
outer=np.column_stack([radii*np.cos(angles),radii*np.sin(angles)])
X=np.vstack([inner,outer]); y=np.array([0]*n_half+[1]*n_half,dtype=int)
`
    }
    case 'checkerboard': {
      return `
centers_by_class={0:[(-3,3),(3,-3)],1:[(3,3),(-3,-3)],2:[(-3,1),(3,-1)],3:[(3,1),(-3,-1)]}
n_each=${p.n_samples}//8
blobs,labels=[],[]
for cls,centers in centers_by_class.items():
    for c in centers:
        pts=np.random.randn(n_each,2)*${p.std}+np.array(c)
        blobs.append(pts); labels.append(np.full(n_each,cls,dtype=int))
X=np.vstack(blobs); y=np.concatenate(labels)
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

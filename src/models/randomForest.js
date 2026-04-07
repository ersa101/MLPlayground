/**
 * Random Forest — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Visualises:
 *   1. Decision boundary heatmap (50×50 mesh, majority vote)
 *   2. Training data scatter (per class)
 *   3. OOB error indicator in title
 *   4. Vote distribution bar chart (right panel, x2/y2) —
 *      for a fixed sample point, shows how many trees voted for each class
 *
 * params: { n_estimators, max_depth, max_features, noise }
 * caseData: one entry from randomForest.json
 */

const CLASS_COLORS = ['#6c63ff', '#f59e0b', '#10b981', '#ef4444', '#3b82f6', '#ec4899']
const CLASS_FILLS  = [
  'rgba(108,99,255,0.18)', 'rgba(245,158,11,0.18)', 'rgba(16,185,129,0.18)',
  'rgba(239,68,68,0.18)',  'rgba(59,130,246,0.18)', 'rgba(236,72,153,0.18)',
]

export async function compute(pyodide, params, caseData) {
  const { n_estimators, max_depth, max_features, noise } = params
  const { type, params: dp } = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp, noise)

  const code = `
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

n_classes = int(np.max(y) + 1)

# ── Fit Random Forest ──────────────────────────────────────────
clf = RandomForestClassifier(
    n_estimators=int(${n_estimators}),
    max_depth=int(${max_depth}),
    max_features=int(${max_features}),
    oob_score=True,
    random_state=42,
    n_jobs=1
)
clf.fit(X, y)

oob_error = float(1.0 - clf.oob_score_)

# ── Decision boundary mesh (50×50) ────────────────────────────
pad = 0.8
x_lo, x_hi = X[:, 0].min() - pad, X[:, 0].max() + pad
y_lo, y_hi = X[:, 1].min() - pad, X[:, 1].max() + pad
grid_n = 50
gx = np.linspace(x_lo, x_hi, grid_n)
gy = np.linspace(y_lo, y_hi, grid_n)
Gx, Gy = np.meshgrid(gx, gy)
mesh = np.column_stack([Gx.ravel(), Gy.ravel()])
Z = clf.predict(mesh).reshape(grid_n, grid_n)

# ── Training accuracy ─────────────────────────────────────────
acc = float(clf.oob_score_)

# ── Vote distribution for centre point ────────────────────────
# Use centroid of data as representative sample point
cx = float(np.mean(X[:, 0]))
cy = float(np.mean(X[:, 1]))
sample_pt = np.array([[cx, cy]])

# Get each tree's prediction for the sample point
tree_votes = np.array([
    int(tree.predict(sample_pt)[0])
    for tree in clf.estimators_
])
vote_counts = [int(np.sum(tree_votes == c)) for c in range(n_classes)]

# ── Feature importances ───────────────────────────────────────
importances = clf.feature_importances_.tolist()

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
    "oob_error":    oob_error,
    "vote_counts":  vote_counts,
    "importances":  importances,
    "sample_pt":    {"x": cx, "y": cy},
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { mesh, class_pts, n_classes, acc, oob_error, vote_counts, importances, sample_pt } = JSON.parse(raw)

  // ── BOUNDARY PLOT (left, x/y) ─────────────────────────────────
  const data = []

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

  // Sample point (centroid)
  const centroidPred = vote_counts.indexOf(Math.max(...vote_counts))
  data.push({
    type: 'scatter', mode: 'markers',
    name: 'Vote sample',
    x: [sample_pt.x], y: [sample_pt.y],
    xaxis: 'x', yaxis: 'y',
    marker: { symbol: 'diamond', size: 14, color: CLASS_COLORS[centroidPred % CLASS_COLORS.length], line: { color: '#fff', width: 2 } },
    hovertemplate: 'Data centroid<br>Forest votes shown right →<extra></extra>',
  })

  // ── VOTE BAR CHART (right panel, x2/y2) ──────────────────────
  const labels = vote_counts.map((_, i) => `Class ${i}`)
  data.push({
    type: 'bar',
    name: 'Tree votes',
    x: labels,
    y: vote_counts,
    xaxis: 'x2', yaxis: 'y2',
    marker: { color: CLASS_COLORS.slice(0, n_classes) },
    text: vote_counts.map(v => `${v}`),
    textposition: 'outside',
    hovertemplate: '%{x}: %{y} votes<extra></extra>',
  })

  // Feature importance as a second bar group
  const featLabels = ['Feature X', 'Feature Y']
  data.push({
    type: 'bar',
    name: 'Feat. importance',
    x: featLabels,
    y: importances,
    xaxis: 'x3', yaxis: 'y3',
    marker: { color: ['#6c63ff', '#f59e0b'] },
    text: importances.map(v => `${(v * 100).toFixed(0)}%`),
    textposition: 'outside',
  })

  const layout = {
    title: {
      text: `Random Forest · ${n_estimators} trees · OOB acc=${(acc * 100).toFixed(1)}% · OOB err=${(oob_error * 100).toFixed(1)}%`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01, xanchor: 'left',
    },
    showlegend: true,
    xaxis:  { title: { text: 'Feature 1', standoff: 8 }, domain: [0, 0.50] },
    yaxis:  { title: { text: 'Feature 2', standoff: 8 } },
    xaxis2: { domain: [0.55, 0.78], anchor: 'y2', title: { text: 'Tree votes (centroid)', font: { size: 10 } } },
    yaxis2: { anchor: 'x2', title: { text: 'Votes', font: { size: 10 } } },
    xaxis3: { domain: [0.82, 1.0], anchor: 'y3', title: { text: 'Importance', font: { size: 10 } } },
    yaxis3: { anchor: 'x3', range: [0, 1.1], title: { text: '', font: { size: 10 } } },
    bargap: 0.3,
  }

  return { data, layout, oobError: oob_error }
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
n4 = ${p.n_samples} // 4
pts, labels = [], []
for cx, cy, lbl in [(-2,-2,0),(2,2,0),(2,-2,1),(-2,2,1)]:
    pts.append(np.random.randn(n4,2)*${noiseVal}+np.array([cx,cy]))
    labels.append(np.full(n4, lbl, dtype=int))
X = np.vstack(pts); y = np.concatenate(labels)
`
    }
    case 'imbalanced': {
      const centers = JSON.stringify(p.centers)
      return `
blobs=[]
for i,(n,c) in enumerate(zip([${p.sizes.join(',')}],${centers})):
    pts=np.random.randn(n,2)*${noiseVal}+np.array(c)
    blobs.append((pts,np.full(n,i,dtype=int)))
X=np.vstack([b[0] for b in blobs]); y=np.concatenate([b[1] for b in blobs])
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
    case 'multi_blob': {
      return `
blobs,labels=[],[]
rng=np.random.RandomState(42)
for cls in range(${p.n_classes}):
    for _ in range(${p.blobs_per_class}):
        center=rng.uniform(-4,4,size=2)
        n=${Math.floor(p.n_samples / (p.n_classes * p.blobs_per_class))}
        pts=rng.randn(n,2)*${noiseVal}+center
        blobs.append(pts); labels.append(np.full(n,cls,dtype=int))
X=np.vstack(blobs); y=np.concatenate(labels)
`
    }
    case 'checkerboard': {
      return `
centers_by_class={0:[(-3,3),(3,-3)],1:[(3,3),(-3,-3)],2:[(-3,1),(3,-1)],3:[(3,1),(-3,-1)]}
n_each=${p.n_samples}//8
blobs,labels=[],[]
for cls,centers in centers_by_class.items():
    for c in centers:
        pts=np.random.randn(n_each,2)*${noiseVal}+np.array(c)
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

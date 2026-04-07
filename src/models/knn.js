/**
 * KNN (K-Nearest Neighbors) — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Visualises:
 *   1. Decision boundary heatmap (50×50 mesh)
 *   2. Training data scatter (per class)
 *   3. Test point (star marker)
 *   4. Distance ring to the K-th nearest neighbor
 *   5. K nearest neighbors highlighted (large outlined markers)
 *
 * params: { k, test_x, test_y, metric }
 * caseData: one entry from knn.json
 */

// Colour palette — one per class (up to 6 classes)
const CLASS_COLORS = ['#6c63ff', '#f59e0b', '#10b981', '#ef4444', '#3b82f6', '#ec4899']
// Softer fill versions for the heatmap background
const CLASS_FILLS  = ['rgba(108,99,255,0.18)', 'rgba(245,158,11,0.18)', 'rgba(16,185,129,0.18)',
                      'rgba(239,68,68,0.18)',   'rgba(59,130,246,0.18)', 'rgba(236,72,153,0.18)']

export async function compute(pyodide, params, caseData) {
  const { k, test_x, test_y, metric = 'euclidean' } = params
  const { type, params: dp } = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp)

  const code = `
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

n_classes = int(np.max(y) + 1)

# ── KNN model ──────────────────────────────────────────────────
k_val    = max(1, min(${k}, len(X)))
metric   = "${metric}"
clf      = KNeighborsClassifier(n_neighbors=k_val, metric=metric)
clf.fit(X, y)

# ── Decision boundary mesh (50×50) ────────────────────────────
pad  = 0.8
x_lo, x_hi = X[:, 0].min() - pad, X[:, 0].max() + pad
y_lo, y_hi = X[:, 1].min() - pad, X[:, 1].max() + pad

grid_n  = 50
gx      = np.linspace(x_lo, x_hi, grid_n)
gy      = np.linspace(y_lo, y_hi, grid_n)
Gx, Gy  = np.meshgrid(gx, gy)
mesh    = np.column_stack([Gx.ravel(), Gy.ravel()])

# Only use first 2 features for boundary vis (extra dims fixed at 0)
if X.shape[1] > 2:
    extra = np.zeros((len(mesh), X.shape[1] - 2))
    mesh_full = np.hstack([mesh, extra])
else:
    mesh_full = mesh
Z = clf.predict(mesh_full).reshape(grid_n, grid_n)

# ── Test point prediction ──────────────────────────────────────
tp = np.array([[${test_x}, ${test_y}]])
if X.shape[1] > 2:
    tp_full = np.hstack([tp, np.zeros((1, X.shape[1] - 2))])
else:
    tp_full = tp

pred_class = int(clf.predict(tp_full)[0])
proba      = clf.predict_proba(tp_full)[0].tolist()

# ── K nearest neighbors of test point ─────────────────────────
dists, idxs = clf.kneighbors(tp_full, n_neighbors=k_val)
neighbor_dists = dists[0].tolist()
neighbor_idxs  = idxs[0].tolist()
kth_dist       = float(dists[0][-1])   # distance to K-th neighbor

# ── Distance ring (circle at K-th neighbor distance) ──────────
ring_n   = 120
angles   = np.linspace(0, 2 * np.pi, ring_n)

# Metric-specific ring shape
if metric == 'manhattan':
    # L1 ball = diamond shape, offset to test point
    ring_x = (${test_x} + kth_dist * np.sign(np.cos(angles)) * np.abs(np.cos(angles))).tolist()
    ring_y = (${test_y} + kth_dist * np.sign(np.sin(angles)) * np.abs(np.sin(angles))).tolist()
elif metric == 'chebyshev':
    # L-inf ball = axis-aligned square, offset to test point
    t = np.linspace(0, 1, 30)
    top    = np.column_stack([kth_dist * (2*t - 1),  np.full(30,  kth_dist)])
    right  = np.column_stack([np.full(30,  kth_dist), kth_dist * (1 - 2*t)])
    bottom = np.column_stack([kth_dist * (1 - 2*t),  np.full(30, -kth_dist)])
    left   = np.column_stack([np.full(30, -kth_dist), kth_dist * (2*t - 1)])
    sq     = np.vstack([top, right, bottom, left])
    ring_x = (sq[:, 0] + ${test_x}).tolist()
    ring_y = (sq[:, 1] + ${test_y}).tolist()
else:
    # Euclidean = circle, offset to test point
    ring_x = (${test_x} + kth_dist * np.cos(angles)).tolist()
    ring_y = (${test_y} + kth_dist * np.sin(angles)).tolist()

# ── Per-class scatter ──────────────────────────────────────────
class_pts = []
for c in range(n_classes):
    mask = y == c
    class_pts.append({"x": X[mask, 0].tolist(), "y": X[mask, 1].tolist()})

# ── Neighbor points ────────────────────────────────────────────
neighbor_pts = {"x": X[neighbor_idxs, 0].tolist(), "y": X[neighbor_idxs, 1].tolist(),
                "classes": y[neighbor_idxs].tolist()}

result = json.dumps({
    "mesh":         {"z": Z.tolist(), "x": gx.tolist(), "y": gy.tolist()},
    "class_pts":    class_pts,
    "neighbor_pts": neighbor_pts,
    "ring":         {"x": ring_x, "y": ring_y},
    "test_pt":      {"x": ${test_x}, "y": ${test_y}, "pred": pred_class, "proba": proba},
    "n_classes":    n_classes,
    "kth_dist":     kth_dist
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { mesh, class_pts, neighbor_pts, ring, test_pt, n_classes, kth_dist } = JSON.parse(raw)

  const data = []

  // ── 1. Decision boundary heatmap ─────────────────────────────
  // Use one heatmap per class so we can colour each region separately.
  // Build binary masks and overlay with class colours.
  for (let c = 0; c < n_classes; c++) {
    // z_mask: 1 where class == c, NaN elsewhere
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

  // ── 2. Training data per class ────────────────────────────────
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
        opacity: 0.75,
        line: { width: 0 },
      },
    })
  })

  // ── 3. Distance ring ──────────────────────────────────────────
  data.push({
    type: 'scatter',
    mode: 'lines',
    name: `Dist to K-th (${kth_dist.toFixed(2)})`,
    x: ring.x,
    y: ring.y,
    line: { color: '#ffffff', width: 1.5, dash: 'dot' },
    showlegend: true,
  })

  // ── 4. Highlighted neighbors ──────────────────────────────────
  data.push({
    type: 'scatter',
    mode: 'markers',
    name: `${params.k} Neighbors`,
    x: neighbor_pts.x,
    y: neighbor_pts.y,
    marker: {
      symbol: 'circle-open',
      size: 16,
      color: neighbor_pts.classes.map(c => CLASS_COLORS[c % CLASS_COLORS.length]),
      line: { width: 2.5 },
    },
  })

  // ── 5. Test point ─────────────────────────────────────────────
  const predColor = CLASS_COLORS[test_pt.pred % CLASS_COLORS.length]
  data.push({
    type: 'scatter',
    mode: 'markers',
    name: `Test → Class ${test_pt.pred}`,
    x: [test_pt.x],
    y: [test_pt.y],
    marker: {
      symbol: 'star',
      size: 18,
      color: predColor,
      line: { color: '#ffffff', width: 1.5 },
    },
  })

  // Probability label under test point
  const probaStr = test_pt.proba.map((p, i) => `C${i}:${(p * 100).toFixed(0)}%`).join(' ')
  const metricLabel = params.metric || 'euclidean'

  const layout = {
    title: {
      text: `KNN · K=${params.k} · ${metricLabel} · pred=Class ${test_pt.pred} [${probaStr}]`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01,
      xanchor: 'left',
    },
    showlegend: true,
    xaxis: { title: { text: 'Feature 1', standoff: 8 } },
    yaxis: { title: { text: 'Feature 2', standoff: 8 }, scaleanchor: 'x', scaleratio: 1 },
  }

  return { data, layout }
}

// ── Dataset snippet factory ────────────────────────────────────

function buildDatasetSnippet(type, p) {
  switch (type) {
    case 'blobs': {
      const centers = JSON.stringify(p.centers)
      return `
from sklearn.datasets import make_blobs
centers = ${centers}
X, y = make_blobs(n_samples=${p.n_samples}, centers=centers, cluster_std=${p.std}, random_state=42)
y = y.astype(int)
`
    }
    case 'anisotropic': {
      const centerA = `[-${(p.stretch / 2).toFixed(1)}, 0]`
      const centerB = `[ ${(p.stretch / 2).toFixed(1)}, 0]`
      return `
from sklearn.datasets import make_blobs
X_raw, y = make_blobs(n_samples=${p.n_samples}, centers=[${centerA}, ${centerB}], cluster_std=0.9, random_state=42)
X = X_raw * np.array([${p.stretch}, 1.0])
y = y.astype(int)
`
    }
    case 'noisy_feature': {
      return `
from sklearn.datasets import make_blobs
X_sig, y = make_blobs(n_samples=${p.n_samples}, centers=[[-2, 0],[2, 0]], cluster_std=${p.signal_std}, random_state=42)
noise = np.random.randn(len(X_sig), 1) * ${p.noise_std}
X = np.hstack([X_sig[:, :1], noise])
y = y.astype(int)
`
    }
    case 'imbalanced': {
      const centers = JSON.stringify(p.centers)
      return `
blobs = []
for i, (n, c) in enumerate(zip([${p.sizes.join(',')}], ${centers})):
    pts = np.random.randn(n, 2) * ${p.std} + np.array(c)
    blobs.append((pts, np.full(n, i, dtype=int)))
X = np.vstack([b[0] for b in blobs])
y = np.concatenate([b[1] for b in blobs])
`
    }
    case 'ring': {
      return `
n_half = ${p.n_samples} // 2
inner  = np.random.randn(n_half, 2) * ${p.inner_std}
angles = np.random.uniform(0, 2 * np.pi, n_half)
radii  = np.random.uniform(${p.ring_r_min}, ${p.ring_r_max}, n_half)
outer  = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
X = np.vstack([inner, outer])
y = np.array([0]*n_half + [1]*n_half, dtype=int)
`
    }
    case 'multi_blob': {
      const nPerClass  = Math.floor(p.n_samples / p.n_classes)
      const blobsPerCl = p.blobs_per_class
      return `
blobs, labels = [], []
rng = np.random.RandomState(42)
for cls in range(${p.n_classes}):
    for _ in range(${blobsPerCl}):
        center = rng.uniform(-4, 4, size=2)
        n      = ${Math.floor(nPerClass / blobsPerCl)}
        pts    = rng.randn(n, 2) * ${p.std} + center
        blobs.append(pts)
        labels.append(np.full(n, cls, dtype=int))
X = np.vstack(blobs)
y = np.concatenate(labels)
`
    }
    case 'high_dim': {
      return `
from sklearn.datasets import make_classification
X_full, y = make_classification(
    n_samples=${p.n_samples},
    n_features=${p.n_informative + p.n_noise},
    n_informative=${p.n_informative},
    n_redundant=0,
    n_repeated=0,
    n_clusters_per_class=1,
    random_state=42
)
X = X_full   # all dims used for KNN distance
y = y.astype(int)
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

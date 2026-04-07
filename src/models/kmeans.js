/**
 * K-Means Clustering — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData object
 *
 * Captures centroid positions at each iteration so the max_iter slider
 * shows centroids in motion (not just final state).
 *
 * params: { k, max_iter, random_seed, n_init? }
 * caseData: one entry from kmeans.json
 *
 * Returns: { data: [...traces], layout: {...}, inertia: number }
 */

const CLUSTER_COLORS = [
  '#6c63ff', '#f59e0b', '#10b981', '#ef4444',
  '#3b82f6', '#ec4899', '#14b8a6', '#f97316',
  '#8b5cf6', '#84cc16', '#06b6d4', '#e11d48',
]

export async function compute(pyodide, params, caseData) {
  const { k, max_iter, random_seed, n_init = 3 } = params
  const datasetParams = caseData.dataset.params
  const datasetType  = caseData.dataset.type

  const datasetSnippet = buildDatasetSnippet(datasetType, datasetParams)

  // Manual K-Means loop in Python so we can capture intermediate centroids
  const code = `
import numpy as np
from sklearn.metrics import pairwise_distances_argmin
import json

np.random.seed(${random_seed})

# ── Dataset ─────────────────────────────────────────────────────
${datasetSnippet}

# ── Manual K-Means with centroid history ─────────────────────────
k_val = max(1, min(${k}, len(X)))
n_iter = max(1, ${max_iter})

# Best-of-n_init runs
best_inertia = None
best_result  = None

for init_run in range(${n_init}):
    rng = np.random.RandomState(${random_seed} + init_run)
    idx = rng.choice(len(X), k_val, replace=False)
    centroids = X[idx].copy()

    centroid_history = [centroids.tolist()]   # iteration 0 = init

    for iteration in range(n_iter):
        labels = pairwise_distances_argmin(X, centroids)
        new_centroids = np.array([
            X[labels == c].mean(axis=0) if (labels == c).any() else centroids[c]
            for c in range(k_val)
        ])
        centroid_history.append(new_centroids.tolist())
        if np.allclose(centroids, new_centroids, atol=1e-6):
            break
        centroids = new_centroids

    # Inertia
    final_labels  = pairwise_distances_argmin(X, centroids)
    inertia = float(sum(
        np.sum((X[final_labels == c] - centroids[c]) ** 2)
        for c in range(k_val)
        if (final_labels == c).any()
    ))

    if best_inertia is None or inertia < best_inertia:
        best_inertia = inertia
        best_result  = {
            "labels":  final_labels.tolist(),
            "history": centroid_history,
            "inertia": inertia
        }

labels    = np.array(best_result["labels"])
history   = best_result["history"]           # list of [[cx, cy], ...] per step
centroids = np.array(history[-1])
inertia   = best_result["inertia"]

# Per-cluster point data
traces = []
for c in range(k_val):
    mask = labels == c
    pts  = X[mask]
    traces.append({
        "x": pts[:, 0].tolist(),
        "y": pts[:, 1].tolist(),
        "cluster": int(c)
    })

result = json.dumps({
    "traces":   traces,
    "history":  history,
    "inertia":  float(inertia),
    "k":        k_val,
    "n_iters":  len(history) - 1
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { traces, history, inertia, k: actualK, n_iters } = JSON.parse(raw)

  const data = []

  // ── Cluster scatter points ────────────────────────────────────
  traces.forEach((t, i) => {
    data.push({
      type: 'scatter',
      mode: 'markers',
      name: `Cluster ${i + 1}`,
      x: t.x,
      y: t.y,
      marker: {
        color: CLUSTER_COLORS[i % CLUSTER_COLORS.length],
        size: 7,
        opacity: 0.70,
        line: { width: 0 },
      },
    })
  })

  // ── Centroid trails (all steps as faint lines) ────────────────
  // history[step][cluster] = [cx, cy]
  for (let c = 0; c < actualK; c++) {
    const trailX = history.map(step => step[c][0])
    const trailY = history.map(step => step[c][1])
    data.push({
      type: 'scatter',
      mode: 'lines',
      name: `Trail ${c + 1}`,
      x: trailX,
      y: trailY,
      showlegend: false,
      line: {
        color: CLUSTER_COLORS[c % CLUSTER_COLORS.length],
        width: 1.5,
        dash: 'dot',
      },
    })
  }

  // ── Final centroids (large X marker) ─────────────────────────
  const finalCx = history[history.length - 1].map(c => c[0])
  const finalCy = history[history.length - 1].map(c => c[1])
  data.push({
    type: 'scatter',
    mode: 'markers',
    name: 'Centroids',
    x: finalCx,
    y: finalCy,
    marker: {
      symbol: 'x',
      size: 16,
      color: '#ffffff',
      line: { color: '#000000', width: 2 },
    },
  })

  // ── Initial centroid positions (small circle, step 0) ─────────
  const initCx = history[0].map(c => c[0])
  const initCy = history[0].map(c => c[1])
  data.push({
    type: 'scatter',
    mode: 'markers',
    name: 'Init positions',
    x: initCx,
    y: initCy,
    showlegend: false,
    marker: {
      symbol: 'circle-open',
      size: 12,
      color: '#ffffff',
      opacity: 0.4,
      line: { width: 1.5 },
    },
  })

  const convergedNote = n_iters < max_iter ? ` (converged at iter ${n_iters})` : ''
  const layout = {
    title: {
      text: `K-Means · K=${actualK} · Inertia=${inertia.toFixed(1)}${convergedNote}`,
      font: { size: 13, color: '#9ca3af' },
      x: 0.01,
      xanchor: 'left',
    },
    showlegend: true,
    xaxis: { title: { text: 'Feature 1', standoff: 8 } },
    yaxis: { title: { text: 'Feature 2', standoff: 8 } },
  }

  return { data, layout, inertia, k: actualK }
}

// ── Dataset snippet factory ────────────────────────────────────

function buildDatasetSnippet(type, params) {
  switch (type) {
    case 'synthetic': {
      const { n_clusters, std, n_samples } = params
      return `
from sklearn.datasets import make_blobs
X, _ = make_blobs(
    n_samples=${n_samples},
    n_features=2,
    centers=${n_clusters},
    cluster_std=${std},
    random_state=42
)
`
    }
    case 'imbalanced': {
      const { sizes, std } = params
      return `
blobs = []
centers_fixed = [[-4, 0], [4, 2], [4, -2]]
for i, n in enumerate([${sizes.join(', ')}]):
    cx, cy = centers_fixed[i]
    pts = np.random.randn(n, 2) * ${std} + np.array([cx, cy])
    blobs.append(pts)
X = np.vstack(blobs)
np.random.shuffle(X)
`
    }
    case 'noisy': {
      const { n_clusters, std, noise_ratio, n_samples } = params
      const n_clean = Math.round(n_samples * (1 - noise_ratio))
      const n_noise = n_samples - n_clean
      return `
from sklearn.datasets import make_blobs
X_clean, _ = make_blobs(n_samples=${n_clean}, n_features=2, centers=${n_clusters}, cluster_std=${std}, random_state=42)
x_min, x_max = X_clean[:, 0].min() - 2, X_clean[:, 0].max() + 2
y_min, y_max = X_clean[:, 1].min() - 2, X_clean[:, 1].max() + 2
noise = np.random.uniform(low=[x_min, y_min], high=[x_max, y_max], size=(${n_noise}, 2))
X = np.vstack([X_clean, noise])
np.random.shuffle(X)
`
    }
    case 'anisotropic': {
      const { n_clusters, n_samples } = params
      return `
from sklearn.datasets import make_blobs
X_raw, _ = make_blobs(n_samples=${n_samples}, n_features=2, centers=${n_clusters}, cluster_std=1.5, random_state=42)
transformation = np.array([[0.6, -0.6], [-0.4, 0.8]])
X = X_raw @ transformation
`
    }
    case 'variable_density': {
      const { n_clusters } = params
      return `
cluster_configs = [
    {"n": 70, "center": [-6, 3],  "std": 0.4},
    {"n": 20, "center": [0,  6],  "std": 0.3},
    {"n": 50, "center": [5,  4],  "std": 0.8},
    {"n": 40, "center": [-4, -3], "std": 0.5},
    {"n": 30, "center": [3, -5],  "std": 0.4},
    {"n": 90, "center": [-1, 0],  "std": 1.2},
][:${n_clusters}]
blobs = []
for cfg in cluster_configs:
    pts = np.random.randn(cfg["n"], 2) * cfg["std"] + np.array(cfg["center"])
    blobs.append(pts)
X = np.vstack(blobs)
`
    }
    case 'ring_blob': {
      const { n_samples } = params
      return `
n_half = ${n_samples} // 2
blob  = np.random.randn(n_half, 2) * 0.5
angles = np.random.uniform(0, 2 * np.pi, n_half)
radii  = np.random.uniform(2.5, 3.5, n_half)
ring   = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
X = np.vstack([blob, ring])
np.random.shuffle(X)
`
    }
    case 'adversarial': {
      const { n_samples } = params
      return `
n_q = ${n_samples} // 4
configs = [
    {"center": [-3.0, 0.5],  "std": 0.35},
    {"center": [-3.0, -0.5], "std": 0.35},
    {"center": [3.0,  0.5],  "std": 0.35},
    {"center": [3.0, -0.5],  "std": 0.35},
]
blobs = []
for cfg in configs:
    pts = np.random.randn(n_q, 2) * cfg["std"] + np.array(cfg["center"])
    blobs.append(pts)
X = np.vstack(blobs)
np.random.shuffle(X)
`
    }
    default:
      return `
from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=150, n_features=2, centers=3, cluster_std=1.0, random_state=42)
`
  }
}

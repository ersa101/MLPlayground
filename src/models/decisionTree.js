/**
 * Decision Tree — Pyodide bridge
 *
 * compute(pyodide, params, caseData) → Plotly-compatible plotData
 *
 * Visualises:
 *   1. Decision boundary heatmap (50×50 mesh)
 *   2. Training data scatter (per class)
 *   3. Sample point (star) + its predicted class
 *   4. Tree structure as a Plotly scatter (node boxes + edges) with
 *      the active path for the sample highlighted in amber
 *
 * params: { max_depth, min_samples_split, sample_x, sample_y }
 * caseData: one entry from decisionTree.json
 */

const CLASS_COLORS = ['#6c63ff', '#f59e0b', '#10b981', '#ef4444', '#3b82f6', '#ec4899']
const CLASS_FILLS  = [
  'rgba(108,99,255,0.18)', 'rgba(245,158,11,0.18)', 'rgba(16,185,129,0.18)',
  'rgba(239,68,68,0.18)',  'rgba(59,130,246,0.18)', 'rgba(236,72,153,0.18)',
]

export async function compute(pyodide, params, caseData) {
  const { max_depth, min_samples_split, sample_x, sample_y } = params
  const { type, params: dp } = caseData.dataset

  const datasetSnippet = buildDatasetSnippet(type, dp)

  const code = `
import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree
import json

np.random.seed(42)

# ── Dataset ────────────────────────────────────────────────────
${datasetSnippet}

n_classes = int(np.max(y) + 1)

# ── Fit decision tree ──────────────────────────────────────────
clf = DecisionTreeClassifier(
    max_depth=int(${max_depth}),
    min_samples_split=int(${min_samples_split}),
    random_state=42
)
clf.fit(X, y)

# ── Decision boundary (50×50 mesh) ────────────────────────────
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
acc = float(np.mean(clf.predict(X) == y))
n_nodes = int(clf.tree_.node_count)
n_leaves = int(np.sum(clf.tree_.children_left == _tree.TREE_LEAF))

# ── Sample point prediction + decision path ───────────────────
sp = np.array([[${sample_x}, ${sample_y}]])
sp_pred = int(clf.predict(sp)[0])
node_indicator = clf.decision_path(sp)
active_nodes = set(node_indicator.indices.tolist())

# ── Tree structure extraction ─────────────────────────────────
tree = clf.tree_
feature_names = ['X', 'Y']

def extract_tree(node_id, depth, x_pos, width):
    """Recursively extract nodes for visualisation."""
    nodes = []
    edges = []

    left  = int(tree.children_left[node_id])
    right = int(tree.children_right[node_id])
    is_leaf = left == _tree.TREE_LEAF

    value = tree.value[node_id][0]
    pred_class = int(np.argmax(value))
    total = float(np.sum(value))
    gini  = float(tree.impurity[node_id])
    n_samp = int(tree.n_node_samples[node_id])

    if is_leaf:
        label = f"Class {pred_class}\\nn={n_samp}"
    else:
        feat = feature_names[tree.feature[node_id]]
        thresh = float(tree.threshold[node_id])
        label = f"{feat} <= {thresh:.2f}\\nn={n_samp}, G={gini:.2f}"

    nodes.append({
        "id":       node_id,
        "label":    label,
        "x":        x_pos,
        "y":        -depth,
        "is_leaf":  is_leaf,
        "pred":     pred_class,
        "active":   node_id in active_nodes,
        "gini":     gini,
        "n":        n_samp,
    })

    if not is_leaf:
        child_width = width / 2
        left_nodes, left_edges = extract_tree(left,  depth + 1, x_pos - child_width, child_width)
        right_nodes, right_edges = extract_tree(right, depth + 1, x_pos + child_width, child_width)
        nodes  += left_nodes + right_nodes
        edges  += left_edges + right_edges
        edges.append({
            "x0": x_pos, "y0": -depth,
            "x1": x_pos - child_width, "y1": -(depth + 1),
            "active": (node_id in active_nodes and left in active_nodes)
        })
        edges.append({
            "x0": x_pos, "y0": -depth,
            "x1": x_pos + child_width, "y1": -(depth + 1),
            "active": (node_id in active_nodes and right in active_nodes)
        })

    return nodes, edges

tree_nodes, tree_edges = extract_tree(0, 0, 0.0, 4.0)

# ── Per-class scatter ──────────────────────────────────────────
class_pts = []
for c in range(n_classes):
    mask = y == c
    class_pts.append({"x": X[mask, 0].tolist(), "y": X[mask, 1].tolist()})

result = json.dumps({
    "mesh":       {"z": Z.tolist(), "x": gx.tolist(), "y": gy.tolist()},
    "class_pts":  class_pts,
    "n_classes":  n_classes,
    "acc":        acc,
    "n_nodes":    n_nodes,
    "n_leaves":   n_leaves,
    "sp_pred":    sp_pred,
    "tree_nodes": tree_nodes,
    "tree_edges": tree_edges,
})
result
`

  const raw = await pyodide.runPythonAsync(code)
  const { mesh, class_pts, n_classes, acc, n_nodes, n_leaves, sp_pred, tree_nodes, tree_edges } = JSON.parse(raw)

  // ── SCATTER PLOT (left panel) ─────────────────────────────────
  const scatterData = []

  // Decision boundary heatmap per class
  for (let c = 0; c < n_classes; c++) {
    const z_mask = mesh.z.map(row => row.map(v => (v === c ? 1 : null)))
    scatterData.push({
      type: 'heatmap',
      x: mesh.x,
      y: mesh.y,
      z: z_mask,
      colorscale: [[0, CLASS_FILLS[c % CLASS_FILLS.length]], [1, CLASS_FILLS[c % CLASS_FILLS.length]]],
      showscale: false,
      hoverinfo: 'skip',
      zmin: 0, zmax: 1,
      xaxis: 'x', yaxis: 'y',
    })
  }

  // Training points
  class_pts.forEach((pts, c) => {
    scatterData.push({
      type: 'scatter', mode: 'markers',
      name: `Class ${c}`,
      x: pts.x, y: pts.y,
      xaxis: 'x', yaxis: 'y',
      marker: { color: CLASS_COLORS[c % CLASS_COLORS.length], size: 7, opacity: 0.75, line: { width: 0 } },
    })
  })

  // Sample point
  scatterData.push({
    type: 'scatter', mode: 'markers',
    name: `Sample → Class ${sp_pred}`,
    x: [sample_x], y: [sample_y],
    xaxis: 'x', yaxis: 'y',
    marker: { symbol: 'star', size: 18, color: CLASS_COLORS[sp_pred % CLASS_COLORS.length], line: { color: '#fff', width: 1.5 } },
  })

  // ── TREE DIAGRAM (right panel via x2/y2) ─────────────────────
  const treeData = []

  // Edges
  const edgeX = [], edgeY = []
  const activeEdgeX = [], activeEdgeY = []
  tree_edges.forEach(e => {
    if (e.active) {
      activeEdgeX.push(e.x0, e.x1, null)
      activeEdgeY.push(e.y0, e.y1, null)
    } else {
      edgeX.push(e.x0, e.x1, null)
      edgeY.push(e.y0, e.y1, null)
    }
  })

  if (edgeX.length) {
    treeData.push({
      type: 'scatter', mode: 'lines',
      x: edgeX, y: edgeY,
      xaxis: 'x2', yaxis: 'y2',
      showlegend: false,
      line: { color: '#4b5563', width: 1.5 },
      hoverinfo: 'skip',
    })
  }
  if (activeEdgeX.length) {
    treeData.push({
      type: 'scatter', mode: 'lines',
      x: activeEdgeX, y: activeEdgeY,
      xaxis: 'x2', yaxis: 'y2',
      name: 'Decision path',
      line: { color: '#f59e0b', width: 3 },
      hoverinfo: 'skip',
    })
  }

  // Node markers — split into active and inactive
  const nodeX = [], nodeY = [], nodeText = [], nodeColors = []
  const activeX = [], activeY = [], activeText = []

  tree_nodes.forEach(n => {
    const baseColor = n.is_leaf ? CLASS_COLORS[n.pred % CLASS_COLORS.length] : '#374151'
    if (n.active) {
      activeX.push(n.x); activeY.push(n.y); activeText.push(n.label)
    } else {
      nodeX.push(n.x); nodeY.push(n.y); nodeText.push(n.label); nodeColors.push(baseColor)
    }
  })

  if (nodeX.length) {
    treeData.push({
      type: 'scatter', mode: 'markers+text',
      x: nodeX, y: nodeY, text: nodeText,
      xaxis: 'x2', yaxis: 'y2',
      showlegend: false,
      textposition: 'top center',
      textfont: { size: 8, color: '#9ca3af' },
      marker: { color: nodeColors, size: 14, line: { color: '#6b7280', width: 1 } },
      hoverinfo: 'text',
    })
  }
  if (activeX.length) {
    treeData.push({
      type: 'scatter', mode: 'markers+text',
      x: activeX, y: activeY, text: activeText,
      xaxis: 'x2', yaxis: 'y2',
      name: 'Active nodes',
      textposition: 'top center',
      textfont: { size: 8, color: '#fbbf24' },
      marker: { color: '#f59e0b', size: 16, line: { color: '#fff', width: 2 } },
      hoverinfo: 'text',
    })
  }

  const data = [...scatterData, ...treeData]

  const layout = {
    title: {
      text: `Decision Tree · depth=${max_depth} · acc=${(acc * 100).toFixed(1)}% · ${n_nodes} nodes / ${n_leaves} leaves`,
      font: { size: 12, color: '#9ca3af' },
      x: 0.01, xanchor: 'left',
    },
    showlegend: true,
    xaxis:  { title: { text: 'Feature 1', standoff: 8 }, domain: [0, 0.52] },
    yaxis:  { title: { text: 'Feature 2', standoff: 8 } },
    xaxis2: { domain: [0.56, 1.0], anchor: 'y2', showgrid: false, zeroline: false, showticklabels: false },
    yaxis2: { anchor: 'x2', showgrid: false, zeroline: false, showticklabels: false },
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
n4 = ${p.n_samples} // 4
pts = []
labels = []
for cx, cy, lbl in [(-2,-2,0),(2,2,0),(2,-2,1),(-2,2,1)]:
    pts.append(np.random.randn(n4,2)*${p.std}+np.array([cx,cy]))
    labels.append(np.full(n4, lbl, dtype=int))
X = np.vstack(pts)
y = np.concatenate(labels)
`
    }
    case 'imbalanced': {
      const centers = JSON.stringify(p.centers)
      return `
blobs=[]
for i,(n,c) in enumerate(zip([${p.sizes.join(',')}],${centers})):
    pts=np.random.randn(n,2)*${p.std}+np.array(c)
    blobs.append((pts,np.full(n,i,dtype=int)))
X=np.vstack([b[0] for b in blobs])
y=np.concatenate([b[1] for b in blobs])
`
    }
    case 'ring': {
      return `
n_half=${p.n_samples}//2
inner=np.random.randn(n_half,2)*${p.inner_std}
angles=np.random.uniform(0,2*np.pi,n_half)
radii=np.random.uniform(${p.ring_r_min},${p.ring_r_max},n_half)
outer=np.column_stack([radii*np.cos(angles),radii*np.sin(angles)])
X=np.vstack([inner,outer])
y=np.array([0]*n_half+[1]*n_half,dtype=int)
`
    }
    case 'multi_blob': {
      const interleave = p.interleave
      if (interleave) {
        return `
configs=[
  {"center":[-3, 3],"cls":0},{"center":[ 3,-3],"cls":0},
  {"center":[ 3, 3],"cls":1},{"center":[-3,-3],"cls":1},
]
n_each=${p.n_samples}//4
blobs,labels=[],[]
for cfg in configs:
    pts=np.random.randn(n_each,2)*${p.std}+np.array(cfg["center"])
    blobs.append(pts); labels.append(np.full(n_each,cfg["cls"],dtype=int))
X=np.vstack(blobs); y=np.concatenate(labels)
`
      }
      return `
blobs,labels=[],[]
rng=np.random.RandomState(42)
for cls in range(${p.n_classes}):
    for _ in range(${p.blobs_per_class}):
        center=rng.uniform(-4,4,size=2)
        n=${Math.floor(p.n_samples / (p.n_classes * p.blobs_per_class))}
        pts=rng.randn(n,2)*${p.std}+center
        blobs.append(pts); labels.append(np.full(n,cls,dtype=int))
X=np.vstack(blobs); y=np.concatenate(labels)
`
    }
    case 'checkerboard': {
      return `
centers_by_class={
  0:[(-3, 3),(3,-3)],
  1:[( 3, 3),(-3,-3)],
  2:[(-3, 1),(3,-1)],
  3:[( 3, 1),(-3,-1)],
}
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

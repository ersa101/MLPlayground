# ML Playground — Master Plan

## Stack (Locked)

| Layer | Technology |
|---|---|
| Frontend | React + Tailwind + Plotly.js + D3.js |
| ML Engine | Pyodide (client-side Python + scikit-learn) |
| Backend | FastAPI (CNN + Q-learning only, Phase 3) |
| Hosting | GitHub Pages (Phase 1) → HuggingFace Spaces (Phase 2) |

---

## Folder Structure

```
ml-playground/
├── public/
├── src/
│   ├── components/
│   │   ├── Sidebar.jsx
│   │   ├── DifficultySelector.jsx
│   │   ├── CaseSelector.jsx
│   │   ├── SliderPanel.jsx
│   │   ├── VisualizationCanvas.jsx
│   │   └── Tooltip.jsx
│   ├── models/
│   │   ├── kmeans.js           # Pyodide bridge
│   │   ├── knn.js
│   │   ├── linear.js
│   │   ├── logistic.js
│   │   ├── exponential.js
│   │   ├── decisionTree.js
│   │   ├── randomForest.js
│   │   ├── svm.js
│   │   ├── gradientBoosting.js
│   │   ├── cnn.js              # backend call
│   │   └── qlearning.js        # backend call
│   ├── cases/
│   │   ├── kmeans.json
│   │   ├── knn.json
│   │   ├── linear.json
│   │   ├── logistic.json
│   │   ├── exponential.json
│   │   ├── decisionTree.json
│   │   ├── randomForest.json
│   │   ├── svm.json
│   │   ├── gradientBoosting.json
│   │   ├── cnn.json
│   │   └── qlearning.json
│   ├── hooks/
│   │   ├── usePyodide.js
│   │   └── useDebounce.js
│   ├── App.jsx
│   └── main.jsx
├── backend/
│   ├── main.py                 # FastAPI entry
│   ├── models/
│   │   ├── cnn.py
│   │   └── qlearning.py
│   └── requirements.txt
├── Dockerfile
├── PLAN.md
├── CONTEXT.md
└── README.md
```

---

## Phase 1 — Core Framework (Week 1–2)

**Goal:** Empty shell that loads, shows sliders, and updates a dummy plot end-to-end.

- [ ] Scaffold React app with Vite
- [ ] Integrate Pyodide — confirm scikit-learn loads in browser
- [ ] Build global layout
  - Sidebar: model selector (11 models)
  - Top bar: difficulty selector (Low / Medium / Hard)
  - Case selector (4 cases per difficulty)
  - Main canvas: visualization area
  - Bottom panel: slider controls
- [ ] Build `SliderPanel` component
  - Debounced at 100ms
  - Label + current value display
  - Min / max / step configurable per model/case
- [ ] Build `VisualizationCanvas` (Plotly.js base)
- [ ] Build `usePyodide` hook (async load, loading state, error state)
- [ ] Build `useDebounce` hook
- [ ] Wire pipeline: slider change → debounce → Pyodide recompute → plot update
- [ ] Confirm pipeline with dummy K-Means before moving on

**Deliverable:** Working shell. No real models yet. Pipeline validated.

---

## Phase 2 — Models via Pyodide (Week 3–6)

Build in this exact order — easiest to hardest. Validate pipeline per model before moving to next.

### Batch 1 — Week 3

#### K-Means Clustering
- Sliders: K, max_iterations, random_seed, noise_level
- Visual: 2D scatter + centroid markers + cluster coloring
- Animation: show centroid movement across iterations
- 12 cases: vary cluster separation, overlap, outliers, dataset size

#### KNN (K-Nearest Neighbors)
- Sliders: K, distance_metric (discrete), test_point_x, test_point_y
- Visual: decision boundary heatmap + distance rings from test point + neighbor highlights
- 12 cases: vary class overlap, noise, feature count, dataset size

### Batch 2 — Week 4

#### Linear Regression
- Sliders: noise_level, sample_size, polynomial_degree, regularization
- Visual: scatter plot + fitted line/curve + residual lines
- 12 cases: vary linearity, outliers, noise, degree of fit

#### Logistic Regression
- Sliders: C (regularization), max_iter, class_separation, noise
- Visual: 2D decision boundary + sigmoid curve panel
- 12 cases: vary class overlap, imbalance, noise, feature correlation

#### Exponential Regression
- Sliders: base, noise, sample_size, x_range
- Visual: scatter + fitted exponential curve
- 12 cases: vary growth rate, noise, outliers, range

### Batch 3 — Week 5

#### Decision Tree
- Sliders: max_depth, min_samples_split, noise, sample_size
- Visual: tree diagram (D3) + active path highlight for a selected sample point
- 12 cases: vary depth limits, noise, class overlap, feature count

#### Random Forest
- Sliders: n_estimators, max_depth, sample_size, noise
- Visual: decision boundary + vote distribution bar chart across trees + OOB error
- 12 cases: vary ensemble size, depth, noise, class balance

### Batch 4 — Week 6

#### SVM (Support Vector Machine)
- Sliders: C, gamma, kernel (discrete: linear/rbf/poly), noise
- Visual: decision boundary + margin band + support vectors highlighted
- 12 cases: vary kernel, separability, noise, C/gamma interaction

#### Gradient Boosting
- Sliders: n_estimators, learning_rate, max_depth, subsample
- Visual: additive contribution chart per tree + cumulative prediction curve
- 12 cases: vary boosting rounds, learning rate, overfitting scenarios

---

## Phase 3 — Heavy Models + Backend (Week 7–8)

- [ ] Scaffold FastAPI backend (`backend/main.py`)
- [ ] Dockerize frontend + backend together
- [ ] Set up CORS, health check endpoint

#### Q-Learning
- Sliders: learning_rate, epsilon, discount_factor, episodes
- Visual: grid world environment + Q-value heatmap updating per episode slider drag
- Backend: FastAPI runs training loop, streams Q-table snapshots
- 12 cases: vary grid size, obstacle placement, reward structure, epsilon decay

#### CNN (Convolutional Neural Network)
- Pre-train lightweight CNN on MNIST — save weights, do NOT retrain live
- Sliders: which_layer (discrete), input_image_selector, brightness, noise_injection
- Visual: filter activation maps per layer as input changes
- Backend: FastAPI runs forward pass only
- 12 cases: vary input digit, noise level, layer depth, filter inspection

- [ ] Deploy to Hugging Face Spaces (Docker)

---

## Phase 4 — Case Content (Week 8–9)

Each model has exactly **12 cases** structured as:

```json
{
  "id": "kmeans_low_1",
  "model": "kmeans",
  "difficulty": "low",
  "case_number": 1,
  "title": "Well-Separated Clusters",
  "description": "Three clearly distinct clusters. Try adjusting K to match the true number.",
  "insight": "When K matches true clusters, inertia drops sharply.",
  "dataset": { "type": "synthetic", "params": { "n_clusters": 3, "std": 0.5 } },
  "sliders": [
    { "id": "k", "label": "K (clusters)", "min": 1, "max": 10, "step": 1, "default": 3 },
    { "id": "max_iter", "label": "Max Iterations", "min": 1, "max": 50, "step": 1, "default": 10 }
  ]
}
```

**Difficulty guidelines:**
- **Low:** Clean data, obvious pattern, forgiving parameters, single key insight
- **Medium:** Some noise, overlapping classes, 2–3 sensitive parameters, requires tuning
- **Hard:** High noise, adversarial setup, parameter interactions matter, non-obvious outcome

All cases stored in `src/cases/[model_name].json`. Never hardcode cases in components.

---

## Phase 5 — Polish + Ship (Week 9–10)

- [ ] Pyodide cold start loading screen with progress indicator (~3–5s warning)
- [ ] "What am I seeing?" tooltip per visualization (explain the visual)
- [ ] "What does this slider do?" tooltip per slider (explain the parameter)
- [ ] "Key insight" callout box per case (appears after interaction)
- [ ] Mobile-responsive layout (basic — tablet minimum)
- [ ] README with GIFs of each model in action (record with LICEcap or similar)
- [ ] GitHub Actions → auto deploy to GitHub Pages on push to `main`
- [ ] HuggingFace Spaces `README.md` with correct metadata header
- [ ] Final Dockerfile test — clean build, confirm all models work

---

## Slider Rules (Enforce Always)

- All sliders debounced at **100ms** — no exceptions
- Every slider has: `id`, `label`, `min`, `max`, `step`, `default`, `description`
- Slider ranges must be **manageable** — user should never feel lost
- Discrete options (kernel type, metric) use a styled segmented control, not a slider
- Slider change always triggers recompute — never requires a "Run" button

---

## Pyodide Rules (Enforce Always)

- Pyodide loads **once** at app start via `usePyodide` hook
- Always show loading state during Pyodide init
- Each model bridge file exposes one function: `compute(params, caseData) → plotData`
- CNN and Q-learning **never** use Pyodide — always call backend API

---

## Backend Rules (Enforce Always)

- Backend only handles CNN and Q-learning
- FastAPI, not Flask
- CORS enabled for GitHub Pages domain
- CNN: forward pass only, weights pre-loaded at startup
- Q-learning: returns full episode history as array, frontend scrubs with slider

---

## Hosting Path

```
Phase 1 → GitHub Pages (free, auto-deploy via GitHub Actions)
           covers: all Pyodide models (9 of 11)

Phase 2 → HuggingFace Spaces Docker (free tier)
           adds: CNN + Q-learning via FastAPI backend
           bonus: ML community discoverability

Phase 3 → HuggingFace paid GPU space ($0.05/hr) only if traffic demands it
```

---

## First Prompt for Claude Code

```
Read CONTEXT.md and PLAN.md fully before writing any code.

Start with Phase 1 only:
1. Scaffold Vite + React + Tailwind project
2. Implement usePyodide hook (async load, loading state, error state)
3. Implement useDebounce hook (100ms)
4. Build base layout: Sidebar + DifficultySelector + CaseSelector + SliderPanel + VisualizationCanvas
5. Wire dummy K-Means through Pyodide to confirm the full pipeline works end-to-end

Follow the folder structure in PLAN.md exactly.
Use cases from JSON files, never hardcode.
Do not start Phase 2 until Phase 1 pipeline is confirmed working.
```

---

## Reminders for Claude Code (Repeat These When Switching Phases)

- Always debounce sliders at 100ms
- Pyodide is async — always handle loading and error states
- Each model file is a Pyodide JS bridge, not raw Python
- Cases always come from `src/cases/[model].json`
- CNN and Q-learning always call FastAPI — never Pyodide
- No "Run" buttons — sliders trigger recompute automatically
- Discrete parameters use segmented controls, not sliders

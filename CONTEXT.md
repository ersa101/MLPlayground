# ML Playground — Project Context

This file contains the full ideation conversation that led to this project.
Feed this to Claude Code along with PLAN.md for full context.

---

## Origin: What Inspired This

OpenAI rolled out **Interactive Visual Explanations** in ChatGPT on March 10, 2026.

- Feature name: "Dynamic Visual Explanations"
- Announced by: Nick Turley, Head of ChatGPT at OpenAI
- What it does: When a user asks about math/science concepts (e.g. Pythagorean theorem, Ohm's law), ChatGPT responds with an interactive module where the user can tweak variables and instantly see how outcomes change
- Covers 70+ topics at launch (math and science)
- Available to all logged-in ChatGPT users, free tier included
- 140 million people use ChatGPT weekly for math and science help

**The gap:** OpenAI's feature covers general math/science. There is nothing equivalent built specifically for **ML model intuition** — showing how hyperparameters, data characteristics, and model internals interact visually in real time.

---

## The Core Idea

An interactive ML playground where:

1. User selects an ML model from a list of 11
2. User selects a difficulty level (Low / Medium / Hard)
3. User selects one of 4 cases at that difficulty
4. User tweaks input parameters via sliders
5. Visualizations update **instantly** showing how the model behaves
6. The goal is to build **intuition** — not just get answers

---

## Models in Scope (11 Total)

| # | Model | Complexity | Engine |
|---|---|---|---|
| 1 | Linear Regression | Low | Pyodide |
| 2 | Logistic Regression | Low | Pyodide |
| 3 | Exponential Regression | Low | Pyodide |
| 4 | Decision Tree | Medium | Pyodide |
| 5 | Random Forest | Medium | Pyodide |
| 6 | SVM | Medium | Pyodide |
| 7 | Gradient Boosting | Medium | Pyodide |
| 8 | KNN | Low | Pyodide |
| 9 | K-Means Clustering | Low | Pyodide |
| 10 | CNN | High | FastAPI backend |
| 11 | Q-Learning | High | FastAPI backend |

---

## Case Structure

Each model has **12 cases** = 3 difficulty levels × 4 cases each.

**Difficulty definitions:**
- **Low (4 cases):** Clean data, obvious pattern, forgiving parameters, single key insight
- **Medium (4 cases):** Some noise, overlapping classes, 2–3 sensitive parameters
- **Hard (4 cases):** High noise, adversarial setup, parameter interactions, non-obvious outcome

---

## The Slider Mechanic (Core UX)

- Every parameter is controlled by a **slider with a manageable range**
- Dragging a slider **instantly** triggers recomputation and visualization update
- No "Run" or "Submit" button — change is immediate
- Discrete parameters (kernel type, distance metric) use a segmented control
- Each slider has a tooltip explaining what the parameter does
- Debounced at 100ms to prevent compute thrashing

---

## Visualization Philosophy

The key differentiator is **showing data propagation and model internals**, not just results.

| Model | What to Visualize |
|---|---|
| Linear Regression | Live fit line + residuals updating |
| Logistic Regression | Decision boundary shifting + sigmoid curve |
| Exponential Regression | Scatter + fitted curve |
| Decision Tree | Tree diagram + active path highlight for a sample |
| Random Forest | Vote distribution across trees + OOB error |
| SVM | Decision boundary + margin band + support vectors |
| Gradient Boosting | Additive tree contributions stacking up |
| KNN | Decision boundary heatmap + distance rings + neighbor highlights |
| K-Means | Centroid movement per iteration + cluster coloring |
| CNN | Filter activation maps per layer (pre-trained, forward pass only) |
| Q-Learning | Grid world + Q-value heatmap updating per episode |

---

## Technical Feasibility Notes

- **Linear/Logistic/Exponential/KNN/K-Means:** Trivially feasible, full client-side
- **Decision Tree/Random Forest:** Tree visualization with D3 is very doable and educational
- **SVM:** Decision boundary + margin visualization is a great teaching tool
- **Gradient Boosting:** Additive contribution per tree is genuinely powerful to see
- **CNN:** Cannot retrain live — must pre-train on MNIST and do forward pass only
- **Q-Learning:** Episode history pre-computed, frontend slider scrubs through it

**Critical decisions:**
- Pyodide for client-side ML (Python in browser, no backend for 9/11 models)
- WebSockets preferred over REST for backend models (avoids HTTP overhead on slider drag)
- Plotly.js for charts, D3.js for tree diagrams and custom visuals
- All datasets are synthetic and small — real-world data kills interactivity

---

## Hosting Strategy

### Free Stack (Start Here)
- **Frontend:** GitHub Pages (auto-deploy via GitHub Actions)
- **Backend:** Hugging Face Spaces (Docker, free tier)
- **Repo:** GitHub, open source, MIT license

### Why Hugging Face Spaces
- ML community already lives there — built-in discoverability
- Supports Docker for custom React + FastAPI setup
- Free GPU hours available (limited)
- Clear paid upgrade path if traffic grows (~$0.05/hr GPU)

### Why NOT
- **AWS/GCP/Azure:** Overkill, costs money, ops overhead not worth it
- **Heroku:** Killed free tier, overpriced
- **Streamlit Cloud:** Limits UI flexibility, bad for custom D3 visualizations
- **Self-hosted VPS:** Maintenance burden not worth it at this stage

### Phased Hosting Plan
```
Phase 1: GitHub Pages + Pyodide (client-side only)
         → covers 9/11 models, zero infra, zero cost

Phase 2: Hugging Face Spaces Docker
         → adds CNN + Q-learning via FastAPI
         → ML community discoverability

Phase 3: HF paid GPU space (~$0.05/hr) only if traffic demands
```

---

## What Makes This Different from Existing Tools

- **Scikit-learn docs:** Static, no interactivity
- **Towards Data Science articles:** Static visuals at best
- **Google Teachable Machine:** Narrow (neural nets only), no hyperparameter exposure
- **Weka/Orange:** Desktop apps, steep learning curve, not visual-first
- **OpenAI's feature:** Math/science only, no ML model internals

This playground is the **only** tool focused on ML model intuition via real-time parameter interaction across all major model families.

---

## Development Principles

1. **Pipeline first** — validate slider → compute → visualize before adding models
2. **One model at a time** — fully working before moving to next
3. **Cases from JSON** — never hardcode cases in components
4. **No Run buttons** — sliders always trigger recompute
5. **Loading states always** — Pyodide takes 3–5s to cold start
6. **Tooltips everywhere** — "What am I seeing?" and "What does this slider do?"
7. **Mobile-responsive** — tablet minimum, phone acceptable

---

## How to Use This Context File

### With Claude Code
```bash
# In your project root:
# Place this file as CONTEXT.md
# Place PLAN.md alongside it
# Then prompt Claude Code:

"Read CONTEXT.md and PLAN.md fully.
Start with Phase 1 from PLAN.md.
Do not skip phases."
```

### When Switching Phases
Remind Claude Code:
- "We have completed Phase X. Now start Phase X+1 from PLAN.md."
- "Always refer to CONTEXT.md for design decisions if unclear."

### When Adding a New Model
Remind Claude Code:
- "Follow the model bridge pattern from existing models in src/models/"
- "Load the case from src/cases/[model].json"
- "CNN and Q-learning call FastAPI — never Pyodide"

---

## Key Constraints (Never Violate)

- Sliders debounced at **100ms** — no exceptions
- CNN: **forward pass only** — weights pre-trained on MNIST at build time
- Q-Learning: **episode history pre-computed** — slider scrubs, does not retrain
- Cases: always from **JSON files** — never hardcoded in components
- Pyodide: loaded **once** at app start — not per model
- No backend for models 1–9 — Pyodide handles all of them

---

*Last updated: March 2026*
*Project: ML Playground — Interactive ML Model Visualizer*

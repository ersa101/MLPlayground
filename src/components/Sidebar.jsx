import React from 'react'

const MODELS = [
  { id: 'linear',          label: 'Linear Regression',    engine: 'pyodide', complexity: 'Low' },
  { id: 'logistic',        label: 'Logistic Regression',  engine: 'pyodide', complexity: 'Low' },
  { id: 'exponential',     label: 'Exponential Reg.',     engine: 'pyodide', complexity: 'Low' },
  { id: 'kmeans',          label: 'K-Means Clustering',   engine: 'pyodide', complexity: 'Low' },
  { id: 'knn',             label: 'KNN',                  engine: 'pyodide', complexity: 'Low' },
  { id: 'decisionTree',    label: 'Decision Tree',        engine: 'pyodide', complexity: 'Medium' },
  { id: 'randomForest',    label: 'Random Forest',        engine: 'pyodide', complexity: 'Medium' },
  { id: 'svm',             label: 'SVM',                  engine: 'pyodide', complexity: 'Medium' },
  { id: 'gradientBoosting',label: 'Gradient Boosting',    engine: 'pyodide', complexity: 'Medium' },
  { id: 'cnn',             label: 'CNN',                  engine: 'backend', complexity: 'High' },
  { id: 'qlearning',       label: 'Q-Learning',           engine: 'backend', complexity: 'High' },
]

const COMPLEXITY_COLORS = {
  Low:    'bg-emerald-900/40 text-emerald-400 border-emerald-800',
  Medium: 'bg-amber-900/40 text-amber-400 border-amber-800',
  High:   'bg-rose-900/40 text-rose-400 border-rose-800',
}

export default function Sidebar({ selectedModel, onSelectModel }) {
  return (
    <aside className="flex flex-col w-56 min-w-[13rem] h-full bg-panel border-r border-border overflow-y-auto">
      {/* Logo / Title */}
      <div className="px-4 pt-5 pb-4 border-b border-border">
        <h1 className="text-lg font-bold text-white tracking-tight">ML Playground</h1>
        <p className="text-xs text-muted mt-0.5">Interactive model intuition</p>
      </div>

      {/* Model list */}
      <nav className="flex-1 p-2 space-y-0.5">
        {MODELS.map(model => {
          const isActive = selectedModel === model.id
          const isBackend = model.engine === 'backend'
          return (
            <button
              key={model.id}
              onClick={() => !isBackend && onSelectModel(model.id)}
              disabled={isBackend}
              title={isBackend ? 'Available in Phase 3 (backend required)' : ''}
              className={`
                w-full flex items-center justify-between px-3 py-2 rounded-lg text-sm text-left
                transition-colors duration-150
                ${isActive
                  ? 'bg-accent text-white font-medium'
                  : isBackend
                    ? 'text-muted cursor-not-allowed opacity-50'
                    : 'text-gray-300 hover:bg-white/5 hover:text-white'
                }
              `}
            >
              <span className="truncate">{model.label}</span>
              <span className={`
                ml-1 shrink-0 text-[10px] px-1.5 py-0.5 rounded border
                ${COMPLEXITY_COLORS[model.complexity]}
              `}>
                {model.complexity}
              </span>
            </button>
          )
        })}
      </nav>

      <div className="px-4 py-3 border-t border-border text-[10px] text-muted">
        Phase 1 · Pyodide
      </div>
    </aside>
  )
}

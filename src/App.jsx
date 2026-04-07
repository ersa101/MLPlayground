import React, { useState, useEffect, useCallback, useMemo } from 'react'
import Sidebar from './components/Sidebar.jsx'
import DifficultySelector from './components/DifficultySelector.jsx'
import CaseSelector from './components/CaseSelector.jsx'
import SliderPanel from './components/SliderPanel.jsx'
import VisualizationCanvas from './components/VisualizationCanvas.jsx'
import { usePyodide } from './hooks/usePyodide.js'
import { useDebounce } from './hooks/useDebounce.js'

// Model bridges (Pyodide)
import { compute as kmeansCompute }           from './models/kmeans.js'
import { compute as knnCompute }              from './models/knn.js'
import { compute as linearCompute }           from './models/linear.js'
import { compute as logisticCompute }         from './models/logistic.js'
import { compute as exponentialCompute }      from './models/exponential.js'
import { compute as decisionTreeCompute }     from './models/decisionTree.js'
import { compute as randomForestCompute }     from './models/randomForest.js'
import { compute as svmCompute }              from './models/svm.js'
import { compute as gradientBoostingCompute } from './models/gradientBoosting.js'

// Case data (from JSON — never hardcoded)
import kmeansCases          from './cases/kmeans.json'
import knnCases             from './cases/knn.json'
import linearCases          from './cases/linear.json'
import logisticCases        from './cases/logistic.json'
import exponentialCases     from './cases/exponential.json'
import decisionTreeCases    from './cases/decisionTree.json'
import randomForestCases    from './cases/randomForest.json'
import svmCases             from './cases/svm.json'
import gradientBoostingCases from './cases/gradientBoosting.json'

// ── Model registry ─────────────────────────────────────────────
const MODEL_CASES = {
  kmeans:           kmeansCases,
  knn:              knnCases,
  linear:           linearCases,
  logistic:         logisticCases,
  exponential:      exponentialCases,
  decisionTree:     decisionTreeCases,
  randomForest:     randomForestCases,
  svm:              svmCases,
  gradientBoosting: gradientBoostingCases,
}
const MODEL_COMPUTE = {
  kmeans:           kmeansCompute,
  knn:              knnCompute,
  linear:           linearCompute,
  logistic:         logisticCompute,
  exponential:      exponentialCompute,
  decisionTree:     decisionTreeCompute,
  randomForest:     randomForestCompute,
  svm:              svmCompute,
  gradientBoosting: gradientBoostingCompute,
}

// ── Helpers ────────────────────────────────────────────────────
function buildDefaultSliderValues(sliders) {
  if (!sliders) return {}
  return Object.fromEntries(sliders.map(s => [s.id, s.default]))
}

// ── App ────────────────────────────────────────────────────────
export default function App() {
  const { pyodide, loading: pyLoading, loadingMessage, error: pyError } = usePyodide()

  const [selectedModel,     setSelectedModel]     = useState('kmeans')
  const [selectedDifficulty,setSelectedDifficulty]= useState('low')
  const [selectedCase,      setSelectedCase]      = useState(null)
  const [sliderValues,      setSliderValues]      = useState({})
  const [plotData,          setPlotData]          = useState(null)
  const [computing,         setComputing]         = useState(false)

  // Debounce slider values at 100ms (per spec — no exceptions)
  const debouncedSliders = useDebounce(sliderValues, 100)

  // ── Derived: cases for current model + difficulty ───────────
  const filteredCases = useMemo(() => {
    const cases = MODEL_CASES[selectedModel] || []
    return cases
      .filter(c => c.difficulty === selectedDifficulty)
      .sort((a, b) => a.case_number - b.case_number)
  }, [selectedModel, selectedDifficulty])

  // ── When model changes: reset difficulty, case, sliders ────
  useEffect(() => {
    setSelectedDifficulty('low')
    setSelectedCase(null)
    setSliderValues({})
    setPlotData(null)
  }, [selectedModel])

  // ── When difficulty changes: reset case, sliders ────────────
  useEffect(() => {
    setSelectedCase(null)
    setSliderValues({})
    setPlotData(null)
  }, [selectedDifficulty])

  // ── Auto-select first case when filtered list changes ───────
  useEffect(() => {
    if (filteredCases.length > 0 && !selectedCase) {
      const first = filteredCases[0]
      setSelectedCase(first)
      setSliderValues(buildDefaultSliderValues(first.sliders))
    }
  }, [filteredCases])

  // ── When a case is manually selected ───────────────────────
  const handleSelectCase = useCallback((c) => {
    setSelectedCase(c)
    setSliderValues(buildDefaultSliderValues(c.sliders))
    setPlotData(null)
  }, [])

  // ── Slider change handler ───────────────────────────────────
  const handleSliderChange = useCallback((id, value) => {
    setSliderValues(prev => ({ ...prev, [id]: value }))
  }, [])

  // ── Pipeline: debouncedSliders + case → Pyodide → plot ─────
  useEffect(() => {
    if (!pyodide || !selectedCase || Object.keys(debouncedSliders).length === 0) return
    const computeFn = MODEL_COMPUTE[selectedModel]
    if (!computeFn) return

    let cancelled = false
    setComputing(true)

    computeFn(pyodide, debouncedSliders, selectedCase)
      .then(result => {
        if (!cancelled) {
          setPlotData(result)
          setComputing(false)
        }
      })
      .catch(err => {
        if (!cancelled) {
          console.error('Compute error:', err)
          setPlotData({ error: err.message || String(err) })
          setComputing(false)
        }
      })

    return () => { cancelled = true }
  }, [pyodide, selectedModel, selectedCase, debouncedSliders])

  // ── Pyodide loading screen ──────────────────────────────────
  if (pyLoading || pyError) {
    return (
      <div className="flex items-center justify-center w-screen h-screen bg-surface">
        <div className="flex flex-col items-center gap-4 max-w-sm text-center px-6">
          {pyError ? (
            <>
              <div className="text-rose-400 text-4xl">✗</div>
              <h2 className="text-white font-semibold">Python runtime failed to load</h2>
              <p className="text-sm text-muted">{pyError}</p>
              <p className="text-xs text-muted">Check your internet connection — Pyodide is loaded from CDN.</p>
            </>
          ) : (
            <>
              <div className="w-10 h-10 border-2 border-accent border-t-transparent rounded-full animate-spin" />
              <h2 className="text-white font-semibold">Initialising Python Runtime</h2>
              <p className="text-sm text-muted">{loadingMessage}</p>
              <div className="w-full bg-border rounded-full h-1.5 mt-2">
                <div className="bg-accent h-1.5 rounded-full animate-pulse w-3/4" />
              </div>
              <p className="text-xs text-muted opacity-60">First load installs scikit-learn (~10s). Subsequent loads use cache.</p>
            </>
          )}
        </div>
      </div>
    )
  }

  // ── Main layout ─────────────────────────────────────────────
  return (
    <div className="flex w-screen h-screen overflow-hidden bg-surface text-white">
      {/* Sidebar */}
      <Sidebar selectedModel={selectedModel} onSelectModel={setSelectedModel} />

      {/* Content area */}
      <div className="flex flex-col flex-1 min-w-0 h-full">

        {/* Top bar: difficulty + case selector */}
        <header className="flex items-center gap-6 px-5 py-3 border-b border-border bg-panel shrink-0 flex-wrap">
          <DifficultySelector
            selected={selectedDifficulty}
            onChange={setSelectedDifficulty}
          />
          <div className="h-5 border-l border-border" />
          <CaseSelector
            cases={filteredCases}
            selectedCaseId={selectedCase?.id}
            onSelectCase={handleSelectCase}
          />
        </header>

        {/* Visualization canvas — fills available space */}
        <main className="flex-1 min-h-0 overflow-hidden">
          <VisualizationCanvas
            plotData={plotData}
            computing={computing}
            caseData={selectedCase}
          />
        </main>

        {/* Slider panel — fixed at bottom */}
        <footer className="shrink-0 border-t border-border bg-panel">
          {/* Case description */}
          {selectedCase && (
            <div className="px-4 pt-2 pb-0 text-xs text-muted">
              <span className="font-medium text-gray-300">{selectedCase.title}: </span>
              {selectedCase.description}
            </div>
          )}
          <SliderPanel
            sliders={selectedCase?.sliders || []}
            values={sliderValues}
            onChange={handleSliderChange}
          />
        </footer>
      </div>
    </div>
  )
}

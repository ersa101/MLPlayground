import React, { useEffect, useRef } from 'react'

// Lazy-load Plotly to avoid bundling issues
let Plotly = null
async function getPlotly() {
  if (!Plotly) {
    Plotly = (await import('plotly.js-dist-min')).default
  }
  return Plotly
}

const PLOTLY_LAYOUT_BASE = {
  paper_bgcolor: '#1a1d27',
  plot_bgcolor: '#1a1d27',
  font: { color: '#d1d5db', family: 'Inter, system-ui, sans-serif', size: 12 },
  margin: { l: 50, r: 20, t: 30, b: 50 },
  xaxis: {
    gridcolor: '#2a2d3a',
    zerolinecolor: '#3a3d4a',
    color: '#6b7280',
  },
  yaxis: {
    gridcolor: '#2a2d3a',
    zerolinecolor: '#3a3d4a',
    color: '#6b7280',
  },
  legend: {
    bgcolor: '#0f1117',
    bordercolor: '#2a2d3a',
    borderwidth: 1,
    font: { color: '#d1d5db', size: 11 },
  },
}

const PLOTLY_CONFIG = {
  displayModeBar: false,
  responsive: true,
}

/**
 * VisualizationCanvas renders Plotly plots from plotData.
 *
 * plotData: { data: [...traces], layout: {...overrides}, insight?: string }
 *
 * When plotData is null (computing), shows a spinner.
 * When plotData has an error key, shows the error message.
 */
export default function VisualizationCanvas({ plotData, computing, caseData }) {
  const containerRef = useRef(null)
  const plotInitialized = useRef(false)

  useEffect(() => {
    if (!plotData || !containerRef.current) return
    if (plotData.error) return

    const layout = {
      ...PLOTLY_LAYOUT_BASE,
      ...(plotData.layout || {}),
      paper_bgcolor: '#1a1d27',
      plot_bgcolor: '#1a1d27',
    }

    // Merge axis overrides while keeping base styles
    if (plotData.layout?.xaxis) {
      layout.xaxis = { ...PLOTLY_LAYOUT_BASE.xaxis, ...plotData.layout.xaxis }
    }
    if (plotData.layout?.yaxis) {
      layout.yaxis = { ...PLOTLY_LAYOUT_BASE.yaxis, ...plotData.layout.yaxis }
    }

    getPlotly().then(pl => {
      if (!containerRef.current) return
      if (!plotInitialized.current) {
        pl.newPlot(containerRef.current, plotData.data, layout, PLOTLY_CONFIG)
        plotInitialized.current = true
      } else {
        pl.react(containerRef.current, plotData.data, layout, PLOTLY_CONFIG)
      }
    })
  }, [plotData])

  // Reset when model/case changes
  useEffect(() => {
    plotInitialized.current = false
  }, [caseData?.id])

  return (
    <div className="relative w-full h-full flex flex-col">
      {/* Insight callout */}
      {caseData?.insight && (
        <div className="mx-4 mt-3 px-4 py-2 rounded-lg bg-accent/10 border border-accent/30 text-xs text-gray-300">
          <span className="font-semibold text-accent">Insight: </span>
          {caseData.insight}
        </div>
      )}

      {/* Plot area */}
      <div className="relative flex-1 min-h-0">
        <div ref={containerRef} className="w-full h-full" />

        {/* Computing overlay */}
        {computing && (
          <div className="absolute inset-0 flex items-center justify-center bg-panel/70 rounded-lg backdrop-blur-sm">
            <div className="flex flex-col items-center gap-3">
              <div className="w-8 h-8 border-2 border-accent border-t-transparent rounded-full animate-spin" />
              <span className="text-xs text-muted">Computing…</span>
            </div>
          </div>
        )}

        {/* Error state */}
        {plotData?.error && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="px-6 py-4 rounded-lg bg-rose-900/30 border border-rose-800 text-rose-300 text-sm max-w-md text-center">
              <div className="font-semibold mb-1">Compute error</div>
              <div className="text-xs opacity-80">{plotData.error}</div>
            </div>
          </div>
        )}

        {/* Empty state — no data yet */}
        {!plotData && !computing && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="text-center text-muted text-sm">
              <div className="text-3xl mb-3 opacity-30">∿</div>
              Select a case and adjust sliders to begin.
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

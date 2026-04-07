import React from 'react'
import Tooltip from './Tooltip.jsx'

/**
 * Renders all sliders and segmented controls for the current case.
 *
 * sliders: array from case JSON — each has: id, label, min, max, step, default, description
 *          discrete options use: type: "segmented", options: [{value, label}]
 * values:  object { sliderId: currentValue }
 * onChange: (sliderId, newValue) => void
 */
export default function SliderPanel({ sliders, values, onChange }) {
  if (!sliders || sliders.length === 0) {
    return <div className="text-xs text-muted italic p-4">No parameters for this case.</div>
  }

  return (
    <div className="flex flex-wrap gap-x-8 gap-y-4 px-4 py-3">
      {sliders.map(slider => {
        const currentValue = values[slider.id] ?? slider.default

        if (slider.type === 'segmented') {
          return (
            <div key={slider.id} className="flex flex-col gap-1.5 min-w-[160px]">
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-medium text-gray-300">{slider.label}</span>
                {slider.description && (
                  <Tooltip text={slider.description}>
                    <span className="text-[10px] text-muted cursor-help border border-border rounded-full w-4 h-4 flex items-center justify-center">?</span>
                  </Tooltip>
                )}
              </div>
              <div className="flex gap-1 flex-wrap">
                {slider.options.map(opt => (
                  <button
                    key={opt.value}
                    onClick={() => onChange(slider.id, opt.value)}
                    className={`
                      px-3 py-1 rounded text-xs border transition-colors duration-100
                      ${currentValue === opt.value
                        ? 'bg-accent border-accent text-white'
                        : 'border-border text-gray-400 hover:border-accent/50 hover:text-white'
                      }
                    `}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          )
        }

        // Standard range slider
        return (
          <div key={slider.id} className="flex flex-col gap-1.5 min-w-[180px] flex-1 max-w-[280px]">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-medium text-gray-300">{slider.label}</span>
                {slider.description && (
                  <Tooltip text={slider.description}>
                    <span className="text-[10px] text-muted cursor-help border border-border rounded-full w-4 h-4 flex items-center justify-center">?</span>
                  </Tooltip>
                )}
              </div>
              <span className="text-xs font-mono text-accent">{currentValue}</span>
            </div>
            <input
              type="range"
              min={slider.min}
              max={slider.max}
              step={slider.step}
              value={currentValue}
              onChange={e => {
                const raw = e.target.value
                const parsed = slider.step % 1 === 0 ? parseInt(raw, 10) : parseFloat(raw)
                onChange(slider.id, parsed)
              }}
              className="w-full"
            />
            <div className="flex justify-between text-[10px] text-muted">
              <span>{slider.min}</span>
              <span>{slider.max}</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}

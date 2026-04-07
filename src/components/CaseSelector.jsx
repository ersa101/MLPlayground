import React from 'react'

/**
 * Shows 4 case buttons for the current difficulty.
 * cases: array of case objects filtered to the current difficulty, sorted by case_number.
 */
export default function CaseSelector({ cases, selectedCaseId, onSelectCase }) {
  if (!cases || cases.length === 0) {
    return <div className="text-xs text-muted italic">No cases available</div>
  }

  return (
    <div className="flex gap-2 flex-wrap">
      {cases.map(c => (
        <button
          key={c.id}
          onClick={() => onSelectCase(c)}
          title={c.description}
          className={`
            px-3 py-1.5 rounded-lg text-sm border transition-colors duration-150
            ${selectedCaseId === c.id
              ? 'bg-accent border-accent text-white font-medium'
              : 'border-border text-gray-400 hover:border-accent/50 hover:text-white'
            }
          `}
        >
          <span className="text-xs text-muted mr-1">#{c.case_number}</span>
          {c.title}
        </button>
      ))}
    </div>
  )
}

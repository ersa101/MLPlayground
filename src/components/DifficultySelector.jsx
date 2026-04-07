import React from 'react'

const DIFFICULTIES = [
  { id: 'low',    label: 'Low',    description: 'Clean data, obvious pattern' },
  { id: 'medium', label: 'Medium', description: 'Some noise, requires tuning' },
  { id: 'hard',   label: 'Hard',   description: 'High noise, adversarial setup' },
]

const STYLES = {
  low:    { active: 'bg-emerald-600 text-white border-emerald-500', inactive: 'border-border text-gray-400 hover:border-emerald-700 hover:text-emerald-400' },
  medium: { active: 'bg-amber-600 text-white border-amber-500',     inactive: 'border-border text-gray-400 hover:border-amber-700 hover:text-amber-400' },
  hard:   { active: 'bg-rose-600 text-white border-rose-500',       inactive: 'border-border text-gray-400 hover:border-rose-700 hover:text-rose-400' },
}

export default function DifficultySelector({ selected, onChange }) {
  return (
    <div className="flex gap-2">
      {DIFFICULTIES.map(d => (
        <button
          key={d.id}
          onClick={() => onChange(d.id)}
          title={d.description}
          className={`
            px-4 py-1.5 rounded-lg text-sm font-medium border transition-colors duration-150
            ${selected === d.id ? STYLES[d.id].active : STYLES[d.id].inactive}
          `}
        >
          {d.label}
        </button>
      ))}
    </div>
  )
}

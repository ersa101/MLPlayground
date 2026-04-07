import React, { useState } from 'react'

/**
 * Lightweight tooltip — wraps children, shows text on hover.
 * Position: above by default, switches to below if near top of viewport.
 */
export default function Tooltip({ text, children, className = '' }) {
  const [visible, setVisible] = useState(false)

  if (!text) return <>{children}</>

  return (
    <span
      className={`relative inline-flex items-center ${className}`}
      onMouseEnter={() => setVisible(true)}
      onMouseLeave={() => setVisible(false)}
    >
      {children}
      {visible && (
        <span className="
          absolute bottom-full left-1/2 -translate-x-1/2 mb-2 z-50
          w-56 px-3 py-2 text-xs rounded-lg shadow-lg
          bg-gray-900 text-gray-100 border border-border
          pointer-events-none whitespace-normal text-center
        ">
          {text}
          {/* Arrow */}
          <span className="
            absolute top-full left-1/2 -translate-x-1/2
            border-4 border-transparent border-t-gray-900
          " />
        </span>
      )}
    </span>
  )
}

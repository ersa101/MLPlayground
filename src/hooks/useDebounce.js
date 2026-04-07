import { useState, useEffect } from 'react'

/**
 * Returns a debounced version of the given value.
 * Updates only after the specified delay (default 100ms) of no changes.
 */
export function useDebounce(value, delay = 100) {
  const [debouncedValue, setDebouncedValue] = useState(value)

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedValue(value)
    }, delay)

    return () => clearTimeout(timer)
  }, [value, delay])

  return debouncedValue
}

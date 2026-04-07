import { useState, useEffect, useRef } from 'react'

/**
 * Loads Pyodide once at app start. Exposes the pyodide instance, loading
 * state, loading message, and any initialization error.
 *
 * Pyodide is loaded from the CDN script tag in index.html (window.loadPyodide).
 * scikit-learn is installed via micropip during init.
 */
export function usePyodide() {
  const [pyodide, setPyodide] = useState(null)
  const [loading, setLoading] = useState(true)
  const [loadingMessage, setLoadingMessage] = useState('Starting Python runtime…')
  const [error, setError] = useState(null)
  const initStarted = useRef(false)

  useEffect(() => {
    // Guard: only init once (StrictMode fires effects twice in dev)
    if (initStarted.current) return
    initStarted.current = true

    async function init() {
      try {
        setLoadingMessage('Loading Pyodide…')
        const py = await window.loadPyodide({
          indexURL: 'https://cdn.jsdelivr.net/pyodide/v0.25.0/full/',
        })

        setLoadingMessage('Installing micropip…')
        await py.loadPackage('micropip')

        setLoadingMessage('Installing scikit-learn (this takes ~10 seconds)…')
        await py.runPythonAsync(`
import micropip
await micropip.install(['scikit-learn', 'numpy'])
        `)

        setLoadingMessage('Ready!')
        setPyodide(py)
        setLoading(false)
      } catch (err) {
        console.error('Pyodide init failed:', err)
        setError(err.message || 'Unknown error initialising Python runtime')
        setLoading(false)
      }
    }

    init()
  }, [])

  return { pyodide, loading, loadingMessage, error }
}

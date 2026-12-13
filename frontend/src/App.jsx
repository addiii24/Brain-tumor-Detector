import { useState } from 'react'
import './App.css'

const API = 'http://localhost:8000'

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const onPick = (e) => {
    const f = e.target.files[0]
    if (!f) return
    setFile(f); setResult(null); setError('')
    setPreview(URL.createObjectURL(f))
  }

  const analyze = async () => {
    if (!file) return
    setLoading(true); setError(''); setResult(null)
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch(`${API}/predict`, { method: 'POST', body: form })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Server error')
      setResult(data)
    } catch (e) {
      setError(e.message || 'Backend se connect nahi ho paya')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <h1>Brain Tumor Detection</h1>
      <p className="sub">MRI slice upload karo (PNG/JPG). Model tumor ka type batayega aur jagah pe circle lagayega.</p>

      <div className="controls">
        <input type="file" accept="image/png,image/jpeg" onChange={onPick} />
        <button onClick={analyze} disabled={!file || loading}>
          {loading ? 'Analyzing…' : 'Analyze'}
        </button>
      </div>

      {error && <div className="error">{error}</div>}

      {preview && (
        <div className="grid">
          <figure>
            <img src={preview} alt="Original" />
            <figcaption>Original</figcaption>
          </figure>
          <figure>
            {result ? <img src={result.overlay} alt="Result" /> : <div className="placeholder">Result yahan aayega</div>}
            <figcaption>Result</figcaption>
          </figure>
        </div>
      )}

      {result && (
        <div className="card">
          {result.tumor_found ? (
            <>
              <h2>Tumor region detect hui: {result.circles.length}</h2>
              <p>
                Type: <b>{result.tumor_type}</b> ({(result.type_confidence * 100).toFixed(1)}% confidence)
              </p>
              {Object.entries(result.type_probs).map(([k, v]) => (
                <div className="bar-row" key={k}>
                  <span>{k}</span>
                  <div className="bar"><div style={{ width: `${v * 100}%` }} /></div>
                  <span>{(v * 100).toFixed(1)}%</span>
                </div>
              ))}
            </>
          ) : (
            <h2>Koi tumor region detect nahi hui</h2>
          )}
          <p className="disclaimer">{result.disclaimer}</p>
        </div>
      )}
    </div>
  )
}

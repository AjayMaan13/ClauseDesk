// Contract review: upload a contract, see the queue, open a review.
import { useEffect, useRef, useState } from 'react'
import {
  listReviews,
  Unauthorized,
  uploadAndReview,
  type QueueItem,
  type Session,
} from './api.ts'
import ReviewDetail from './ReviewDetail.tsx'
import { STATUS_LABELS } from './review.ts'

type Props = { session: Session; onExpired: () => void }

export default function Reviews({ session, onExpired }: Props) {
  const [filter, setFilter] = useState<'awaiting_approval' | 'all'>('awaiting_approval')
  const [items, setItems] = useState<QueueItem[] | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)

  function fail(problem: unknown) {
    if (problem instanceof Unauthorized) onExpired()
    else setError((problem as Error).message)
  }

  // Load the queue, and again every 4 seconds while the queue is on screen.
  const { token } = session
  useEffect(() => {
    if (selected !== null) return
    let stop = false
    async function load() {
      try {
        const loaded = await listReviews(token, filter === 'all' ? undefined : filter)
        if (!stop) setItems(loaded)
      } catch (problem) {
        if (stop) return
        if (problem instanceof Unauthorized) onExpired()
        else setError((problem as Error).message)
      }
    }
    void load()
    const timer = setInterval(load, 4000)
    return () => {
      stop = true
      clearInterval(timer)
    }
  }, [token, filter, selected, onExpired])

  async function upload(file: File) {
    setUploading(true)
    setError('')
    try {
      setSelected(await uploadAndReview(session.token, file))
    } catch (problem) {
      fail(problem)
    } finally {
      setUploading(false)
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  if (selected !== null) {
    return (
      <ReviewDetail session={session} id={selected} onBack={() => setSelected(null)} onExpired={onExpired} />
    )
  }

  return (
    <section>
      <div className="card">
        <h2>Review a contract</h2>
        <p className="muted">
          Upload a .pdf, .txt or .md file (up to 5 MB). It is checked against the ten contract
          rules and a draft reply is prepared. Nothing is approved or sent until you decide.
        </p>
        <input
          ref={fileInput}
          type="file"
          accept=".pdf,.txt,.md"
          disabled={uploading}
          aria-label="Contract file"
          onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])}
        />
        {uploading && <p className="muted">Uploading…</p>}
        {error && <p className="error">{error}</p>}
      </div>

      <div className="card">
        <header>
          <h2>Queue</h2>
          <select value={filter} onChange={(e) => setFilter(e.target.value as typeof filter)} aria-label="Show">
            <option value="awaiting_approval">Needs a decision</option>
            <option value="all">All reviews</option>
          </select>
        </header>
        {items === null ? (
          <p className="muted">Loading…</p>
        ) : items.length === 0 ? (
          <p className="muted">Nothing here.</p>
        ) : (
          <table>
            <thead>
              <tr><th>#</th><th>Contract</th><th>Status</th><th>Flags</th><th>Started by</th><th>When</th><th /></tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.id}>
                  <td>{item.id}</td>
                  <td>{item.title}</td>
                  <td><span className={`badge ${item.status}`}>{STATUS_LABELS[item.status]}</span></td>
                  <td>
                    {item.flagged}
                    {item.high_severity > 0 && <span className="error"> ({item.high_severity} high)</span>}
                  </td>
                  <td>{item.created_by}</td>
                  <td>{new Date(item.created_at).toLocaleString()}</td>
                  <td><button className="link" onClick={() => setSelected(item.id)}>Open</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  )
}

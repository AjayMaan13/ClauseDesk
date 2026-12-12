// The audit trail: who did what, when, with which model and prompt version.
import { useEffect, useState } from 'react'
import { listAudit, Unauthorized, type AuditEvent, type Session } from './api.ts'
import { describeAudit } from './review.ts'

export default function Audit({ session, onExpired }: { session: Session; onExpired: () => void }) {
  const [events, setEvents] = useState<AuditEvent[] | null>(null)
  const [error, setError] = useState('')
  const [refreshes, setRefreshes] = useState(0) // bumping this loads the trail again

  const { token } = session
  useEffect(() => {
    let stop = false
    async function load() {
      try {
        const loaded = await listAudit(token)
        if (!stop) setEvents(loaded)
      } catch (problem) {
        if (stop) return
        if (problem instanceof Unauthorized) onExpired()
        else setError((problem as Error).message)
      }
    }
    void load()
    return () => {
      stop = true
    }
  }, [token, refreshes, onExpired])

  return (
    <section className="card">
      <header>
        <h2>Audit trail</h2>
        <button className="link" onClick={() => setRefreshes((n) => n + 1)}>Refresh</button>
      </header>
      {error && <p className="error">{error}</p>}
      {events === null ? (
        <p className="muted">Loading…</p>
      ) : events.length === 0 ? (
        <p className="muted">No events yet.</p>
      ) : (
        <table>
          <thead>
            <tr><th>When</th><th>Who</th><th>What</th><th>Model</th><th>Prompt</th></tr>
          </thead>
          <tbody>
            {events.map((event) => (
              <tr key={event.id}>
                <td>{new Date(event.at).toLocaleString()}</td>
                <td>{event.user}</td>
                <td>{describeAudit(event)}</td>
                <td>{String(event.detail.model ?? '')}</td>
                <td>{String(event.detail.prompt_version ?? '')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

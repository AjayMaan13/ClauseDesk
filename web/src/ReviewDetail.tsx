// One review: what was found, the drafted reply, and the person's decision.
import { useEffect, useState } from 'react'
import {
  decide,
  getChunk,
  getReview,
  Unauthorized,
  type Chunk,
  type DecisionInput,
  type Review,
  type Session,
} from './api.ts'
import { chosenDecision, cleanExplanation, rejectProblem, sortFindings, STATUS_LABELS } from './review.ts'
import SourcePanel from './SourcePanel.tsx'

type Props = { session: Session; id: number; onBack: () => void; onExpired: () => void }

export default function ReviewDetail({ session, id, onBack, onExpired }: Props) {
  const [review, setReview] = useState<Review | null>(null)
  const [draft, setDraft] = useState('') // the reply as the person is editing it
  const [reason, setReason] = useState('') // why they would reject
  const [source, setSource] = useState<Chunk | null>(null) // the clause being read
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  function fail(problem: unknown) {
    if (problem instanceof Unauthorized) onExpired()
    else setError((problem as Error).message)
  }

  // Load the review; while it is still being worked on, look again every 2 seconds.
  const { token } = session
  useEffect(() => {
    let stop = false
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const loaded = await getReview(token, id)
        if (stop) return
        setReview(loaded)
        // The first time the drafted reply arrives, put it in the editing box.
        setDraft((current) => current || loaded.draft || '')
        if (loaded.status === 'processing') timer = setTimeout(load, 2000)
      } catch (problem) {
        if (stop) return
        if (problem instanceof Unauthorized) onExpired()
        else setError((problem as Error).message)
      }
    }
    void load()
    return () => {
      stop = true
      clearTimeout(timer)
    }
  }, [token, id, onExpired])

  async function send(input: DecisionInput) {
    setBusy(true)
    setError('')
    try {
      setReview(await decide(session.token, id, input))
    } catch (problem) {
      fail(problem)
    } finally {
      setBusy(false)
    }
  }

  async function openClause(chunkId: number) {
    try {
      setSource(await getChunk(session.token, chunkId))
    } catch (problem) {
      fail(problem)
    }
  }

  if (!review) {
    return (
      <div>
        <button className="link" onClick={onBack}>← Back to the queue</button>
        {error ? <p className="error">{error}</p> : <p className="muted">Loading…</p>}
      </div>
    )
  }

  const waiting = review.status === 'awaiting_approval'
  const how = chosenDecision(review.draft, draft)
  const cannotReject = rejectProblem(reason)

  return (
    <div className="columns">
      <section>
        <button className="link" onClick={onBack}>← Back to the queue</button>

        <article className="card">
          <header>
            <div>
              <h2>{review.document.title}</h2>
              <span className="muted">
                Review {review.id} · started by {review.created_by} ·{' '}
                {new Date(review.created_at).toLocaleString()}
              </span>
            </div>
            <span className={`badge ${review.status}`}>{STATUS_LABELS[review.status]}</span>
          </header>
          {review.status === 'processing' && <p className="muted">Checking the ten rules…</p>}
          {review.error && <p className="error">The review failed: {review.error}</p>}
        </article>

        {review.findings.length > 0 && (
          <article className="card">
            <h2>Findings</h2>
            <table>
              <thead>
                <tr><th>Rule</th><th>Severity</th><th>Result</th><th>What the contract says</th></tr>
              </thead>
              <tbody>
                {sortFindings(review.findings).map((f) => (
                  <tr key={f.rule_id} className={f.flagged ? 'flagged' : ''}>
                    <td>{f.rule_id}</td>
                    <td><span className={`badge ${f.severity}`}>{f.severity}</span></td>
                    <td><span className={`badge ${f.verdict}`}>{f.verdict}</span></td>
                    <td>
                      {cleanExplanation(f.explanation)}
                      {f.chunk_id !== null && (
                        <>
                          {' '}
                          <button className="link" onClick={() => openClause(f.chunk_id!)}>
                            Read the clause
                          </button>
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </article>
        )}

        {review.draft != null && (
          <article className="card">
            <h2>Draft reply to the vendor</h2>
            <p className="muted">Nothing is sent. This is the text that will be recorded as the decision.</p>
            {waiting ? (
              <textarea
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                rows={10}
                aria-label="Draft reply"
              />
            ) : (
              <p className="text">{review.approval?.edited_draft ?? review.draft}</p>
            )}
          </article>
        )}

        {waiting && (
          <article className="card">
            <h2>Your decision</h2>
            <div className="actions left">
              <button disabled={busy || !draft.trim()} onClick={() => send(
                how === 'approve' ? { decision: 'approve' } : { decision: 'edit', edited_draft: draft },
              )}>
                {how === 'approve' ? 'Approve' : 'Approve with my edits'}
              </button>
            </div>
            <label>
              Or reject, and say why
              <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Why is this not acceptable?" />
            </label>
            <div className="actions left">
              <button className="danger" disabled={busy || cannotReject !== null} title={cannotReject ?? ''}
                onClick={() => send({ decision: 'reject', reason })}>
                Reject
              </button>
            </div>
            {error && <p className="error">{error}</p>}
          </article>
        )}

        {review.approval && (
          <article className="card">
            <h2>Decision</h2>
            <p>
              <strong>{review.approval.decision === 'reject' ? 'Rejected' : review.approval.decision === 'edit' ? 'Approved with edits' : 'Approved'}</strong>{' '}
              by {review.approval.user} on {new Date(review.approval.decided_at).toLocaleString()}.
            </p>
            {review.approval.reason && <p>Reason: {review.approval.reason}</p>}
            <p className="muted">Model {review.model} · prompt {review.prompt_version}</p>
          </article>
        )}
      </section>

      {source && <SourcePanel source={source} onClose={() => setSource(null)} />}
    </div>
  )
}

import { useEffect, useRef, useState, type FormEvent } from 'react'
import { apply, close, started, type Answer, type Step, type Status } from './answer.ts'
import { ask, getChunk, Unauthorized, type Chunk, type Session } from './api.ts'

const BADGES: Record<Status, string> = {
  working: 'Unverified',
  verified: 'Citations verified',
  not_found: 'Not found',
  retracted: 'Withdrawn',
  blocked: 'Blocked',
  error: 'Error',
  stopped: 'Stopped',
}

function describe(step: Step) {
  const { query, source, amount_cad, chunk_id } = step.arguments
  if (step.tool === 'search_documents') return `Searched ${source}: “${query}”`
  if (step.tool === 'get_section') return `Read the section around chunk ${chunk_id}`
  if (step.tool === 'check_approval_threshold')
    return `Checked the approval rule for $${Number(amount_cad).toLocaleString('en-CA')}`
  return step.tool
}

/** Plain text, with [c:12] markers turned into numbered source buttons. */
function AnswerText({ answer, onOpen }: { answer: Answer; onOpen: (id: number) => void }) {
  const numbers = new Map<number, number>()
  const parts = answer.text.split(/(\[[^[\]]*c:\s*\d+[^[\]]*\])/)
  return (
    <p className="text">
      {parts.map((part, index) => {
        if (index % 2 === 0) return part
        return [...part.matchAll(/c:\s*(\d+)/g)].map((match) => {
          const id = Number(match[1])
          if (!numbers.has(id)) numbers.set(id, numbers.size + 1)
          return (
            <button
              key={`${index}-${id}`}
              className="cite"
              disabled={answer.status !== 'verified'}
              onClick={() => onOpen(id)}
              aria-label={`Open source ${numbers.get(id)}`}
            >
              {numbers.get(id)}
            </button>
          )
        })
      })}
    </p>
  )
}

export default function Ask({ session, onExpired }: { session: Session; onExpired: () => void }) {
  const [question, setQuestion] = useState('')
  const [asked, setAsked] = useState('')
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [source, setSource] = useState<Chunk | null>(null)
  const [firstText, setFirstText] = useState<number | null>(null)
  const running = useRef<AbortController | null>(null)

  useEffect(() => () => running.current?.abort(), [])

  async function submit(event?: FormEvent) {
    event?.preventDefault()
    const text = question.trim()
    if (!text || answer?.status === 'working') return
    const controller = new AbortController()
    running.current = controller
    setAsked(text)
    setSource(null)
    setFirstText(null)
    setAnswer(started)
    const start = performance.now()
    let sawText = false
    try {
      await ask(session.token, text, controller.signal, (serverEvent) => {
        if (serverEvent.event === 'token' && !sawText) {
          sawText = true
          setFirstText(performance.now() - start)
        }
        setAnswer((current) => apply(current!, serverEvent))
      })
      setAnswer((current) => close(current!, 'lost'))
    } catch (problem) {
      if (problem instanceof Unauthorized) return onExpired()
      setAnswer((current) => close(current!, controller.signal.aborted ? 'stopped' : 'lost'))
    }
  }

  async function open(id: number) {
    try {
      setSource(await getChunk(session.token, id))
    } catch (problem) {
      if (problem instanceof Unauthorized) onExpired()
    }
  }

  const working = answer?.status === 'working'

  return (
    <div className="columns">
      <section>
        <form className="card" onSubmit={submit}>
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                submit()
              }
            }}
            placeholder="Can I buy a $40k tool with one quote?"
            aria-label="Your question"
            maxLength={1000}
            rows={3}
          />
          <div className="actions">
            {working ? (
              <button type="button" onClick={() => running.current?.abort()}>
                Stop
              </button>
            ) : (
              <button type="submit" disabled={!question.trim()}>
                Ask
              </button>
            )}
          </div>
        </form>

        {answer && (
          <article className="card" aria-live="polite">
            <header>
              <h2>{asked}</h2>
              <span className={`badge ${answer.status}`}>{BADGES[answer.status]}</span>
            </header>

            <ol className="steps">
              {answer.steps.map((step, index) => (
                <li key={index}>
                  {describe(step)}
                  <span className="muted">
                    {' · '}
                    {step.error ??
                      `${step.chunk_ids.length} result${step.chunk_ids.length === 1 ? '' : 's'}`}{' '}
                    · {step.ms} ms
                  </span>
                </li>
              ))}
              {working && !answer.text && <li className="muted">Thinking…</li>}
            </ol>

            {answer.text && <AnswerText answer={answer} onOpen={open} />}
            {answer.note && <p className="error">{answer.note}</p>}

            {answer.citations.length > 0 && (
              <ol className="sources">
                {answer.citations.map((citation) => (
                  <li key={citation.id}>
                    <button className="link" onClick={() => open(citation.id)}>
                      {citation.title}
                      {citation.section && ` › ${citation.section}`}
                    </button>
                  </li>
                ))}
              </ol>
            )}

            {answer.done && (
              <footer className="muted">
                {answer.done.redacted.length > 0 &&
                  `Removed before sending: ${answer.done.redacted.join(', ')}. `}
                {firstText !== null && `First text after ${(firstText / 1000).toFixed(1)} s. `}
                {`Total ${(answer.done.ms / 1000).toFixed(1)} s, `}
                {`${answer.done.tool_steps} step${answer.done.tool_steps === 1 ? '' : 's'}, `}
                {`$${answer.done.chat_cost_usd.toFixed(5)} model cost.`}
              </footer>
            )}
          </article>
        )}
      </section>

      {source && (
        <aside className="card">
          <header>
            <h2>{source.title}</h2>
            <button className="link" onClick={() => setSource(null)}>
              Close
            </button>
          </header>
          <p className="muted">
            {source.section}
            {source.page !== null && ` · page ${source.page}`}
          </p>
          <p className="text">{source.content}</p>
        </aside>
      )}
    </div>
  )
}

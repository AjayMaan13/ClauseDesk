// The Ask screen: a question box, the streamed answer, and the source panel.
import { useEffect, useRef, useState, type FormEvent } from 'react'
import AnswerCard from './AnswerCard.tsx'
import { apply, close, started, type Answer } from './answer.ts'
import { ask, getChunk, Unauthorized, type Chunk, type Session } from './api.ts'
import SourcePanel from './SourcePanel.tsx'

export default function Ask({ session, onExpired }: { session: Session; onExpired: () => void }) {
  const [question, setQuestion] = useState('') // what is typed in the box
  const [asked, setAsked] = useState('') // the question being answered
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [source, setSource] = useState<Chunk | null>(null) // the open citation
  const [firstText, setFirstText] = useState<number | null>(null) // ms to first text
  const running = useRef<AbortController | null>(null) // lets Stop cancel the request

  // Leaving the page cancels the request, so the server stops spending.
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
      // Each event from the server updates the answer on screen (see answer.ts).
      await ask(session.token, text, controller.signal, (serverEvent) => {
        if (serverEvent.event === 'token' && !sawText) {
          sawText = true
          setFirstText(performance.now() - start)
        }
        setAnswer((current) => apply(current!, serverEvent))
      })
      // The server closed the stream. If no final event arrived, that is an error.
      setAnswer((current) => close(current!, 'lost'))
    } catch (problem) {
      if (problem instanceof Unauthorized) return onExpired()
      setAnswer((current) => close(current!, controller.signal.aborted ? 'stopped' : 'lost'))
    }
  }

  async function openSource(id: number) {
    try {
      setSource(await getChunk(session.token, id))
    } catch (problem) {
      if (problem instanceof Unauthorized) onExpired()
    }
  }

  return (
    <div className="columns">
      <section>
        <form className="card" onSubmit={submit}>
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault() // Enter sends; Shift+Enter adds a line
                submit()
              }
            }}
            placeholder="Can I buy a $40k tool with one quote?"
            aria-label="Your question"
            maxLength={1000}
            rows={3}
          />
          <div className="actions">
            {answer?.status === 'working' ? (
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
          <AnswerCard asked={asked} answer={answer} firstText={firstText} onOpen={openSource} />
        )}
      </section>

      {source && <SourcePanel source={source} onClose={() => setSource(null)} />}
    </div>
  )
}

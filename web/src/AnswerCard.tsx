// Shows one question's answer: the steps taken, the text, its sources and the totals.
import type { Answer, Status, Step } from './answer.ts'

const BADGES: Record<Status, string> = {
  working: 'Unverified', // text may already be streaming, but nothing has been checked
  verified: 'Citations verified',
  not_found: 'Not found',
  retracted: 'Withdrawn',
  blocked: 'Blocked',
  error: 'Error',
  stopped: 'Stopped',
}

/** One readable line per tool the agent used. */
function describe(step: Step) {
  const { query, source, amount_cad, chunk_id } = step.arguments
  if (step.tool === 'search_documents') return `Searched ${source}: “${query}”`
  if (step.tool === 'get_section') return `Read the section around chunk ${chunk_id}`
  if (step.tool === 'check_approval_threshold')
    return `Checked the approval rule for $${Number(amount_cad).toLocaleString('en-CA')}`
  return step.tool
}

function plural(count: number, word: string) {
  return `${count} ${word}${count === 1 ? '' : 's'}`
}

/**
 * The answer text, with [c:12] markers turned into numbered buttons.
 * The buttons only work once the answer is verified.
 */
function AnswerText({ answer, onOpen }: { answer: Answer; onOpen: (id: number) => void }) {
  const numbers = new Map<number, number>() // chunk id -> 1, 2, 3 in order of first use
  // Splitting on a pattern with a capture group keeps the markers in the list,
  // at the odd positions: [text, marker, text, marker, ...].
  const parts = answer.text.split(/(\[[^[\]]*c:\s*\d+[^[\]]*\])/)
  return (
    <p className="text">
      {parts.map((part, index) => {
        if (index % 2 === 0) return part // ordinary text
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

type Props = {
  asked: string
  answer: Answer
  firstText: number | null // ms until the first text appeared
  onOpen: (chunkId: number) => void
}

export default function AnswerCard({ asked, answer, firstText, onOpen }: Props) {
  const working = answer.status === 'working'

  return (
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
              {step.error ?? plural(step.chunk_ids.length, 'result')} · {step.ms} ms
            </span>
          </li>
        ))}
        {working && !answer.text && <li className="muted">Thinking…</li>}
      </ol>

      {answer.text && <AnswerText answer={answer} onOpen={onOpen} />}
      {answer.note && <p className="error">{answer.note}</p>}

      {answer.citations.length > 0 && (
        <ol className="sources">
          {answer.citations.map((citation) => (
            <li key={citation.id}>
              <button className="link" onClick={() => onOpen(citation.id)}>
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
          {answer.done.cached && 'Answered from the cache (the same question was verified before). '}
          {`Total ${(answer.done.ms / 1000).toFixed(1)} s, `}
          {`${plural(answer.done.tool_steps, 'step')}, `}
          {`$${answer.done.chat_cost_usd.toFixed(5)} model cost.`}
        </footer>
      )}
    </article>
  )
}

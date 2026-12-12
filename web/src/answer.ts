// What the screen shows for one question, and how each server event changes it.
//
// apply() is a "reducer": (current answer, event) -> new answer. It never edits
// the old object, which is how React notices that something changed.
//
// The rule that matters: text is shown while streaming but is UNVERIFIED. It only
// counts once a 'verified' event arrives. 'retracted', 'blocked', 'error', a
// 'reset', Stop and a lost connection all remove it, so unchecked text is never
// left on screen.
import type { ServerEvent } from './sse.ts'

export type Step = {
  tool: string
  arguments: Record<string, unknown>
  ms: number
  chunk_ids: number[]
  error: string | null
}
export type Citation = { id: number; title: string; section: string | null }
export type Done = {
  ms: number
  tool_steps: number
  chat_cost_usd: number
  redacted: string[]
  cached?: boolean // the whole answer came from the answer cache
}
export type Status =
  | 'working'
  | 'verified'
  | 'not_found'
  | 'retracted'
  | 'blocked'
  | 'error'
  | 'stopped'

export type Answer = {
  status: Status
  steps: Step[]
  text: string // unverified until status is 'verified'
  citations: Citation[]
  note: string
  done: Done | null
}

export const started: Answer = {
  status: 'working',
  steps: [],
  text: '',
  citations: [],
  note: '',
  done: null,
}

export function apply(answer: Answer, { event, data }: ServerEvent): Answer {
  switch (event) {
    case 'step':
      return { ...answer, steps: [...answer.steps, data] }
    case 'token':
      return { ...answer, text: answer.text + data.text }
    case 'reset':
      return { ...answer, text: '' }
    case 'verified':
      return {
        ...answer,
        status: data.status === 'not_found' ? 'not_found' : 'verified',
        text: data.answer,
        citations: data.citations,
      }
    case 'retracted':
    case 'blocked':
    case 'error':
      return { ...answer, status: event, text: '', note: data.message }
    case 'done':
      return { ...answer, done: data }
    default:
      return answer
  }
}

/** The stream closed. Text that was never verified is not left on screen. */
export function close(answer: Answer, why: 'stopped' | 'lost'): Answer {
  if (answer.status !== 'working') return answer
  return why === 'stopped'
    ? { ...answer, status: 'stopped', text: '', note: 'Stopped before the answer was checked.' }
    : { ...answer, status: 'error', text: '', note: 'The connection was lost. Please try again.' }
}

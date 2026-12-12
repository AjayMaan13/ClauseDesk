import { createParser, type ServerEvent } from './sse.ts'

export type Session = { token: string; role: string; username: string }
export type Chunk = {
  id: number
  title: string
  section: string | null
  page: number | null
  content: string
}

export class Unauthorized extends Error {}

async function check(response: Response) {
  if (response.status === 401) throw new Unauthorized('Please sign in again.')
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'The request failed.')
  }
  return response
}

export async function login(username: string, password: string): Promise<Session> {
  const response = await fetch('/api/login', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  const { token, role } = await (await check(response)).json()
  return { token, role, username }
}

export async function getChunk(token: string, id: number): Promise<Chunk> {
  const response = await fetch(`/api/chunks/${id}`, {
    headers: { authorization: `Bearer ${token}` },
  })
  return (await check(response)).json()
}

export async function ask(
  token: string,
  question: string,
  signal: AbortSignal,
  onEvent: (event: ServerEvent) => void,
) {
  const response = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: `Bearer ${token}` },
    body: JSON.stringify({ question }),
    signal,
  })
  await check(response)
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader()
  const feed = createParser(onEvent)
  for (;;) {
    const { value, done } = await reader.read()
    if (done) return
    feed(value)
  }
}

// --- contract review ---------------------------------------------------------

export type Finding = {
  rule_id: string
  verdict: 'ok' | 'violation' | 'missing' | 'unclear'
  flagged: boolean
  severity: 'high' | 'medium' | 'low'
  chunk_id: number | null
  explanation: string
}
export type Approval = {
  user: string
  decision: 'approve' | 'edit' | 'reject'
  reason: string | null
  edited_draft: string | null
  decided_at: string
}
export type ReviewStatus = 'processing' | 'awaiting_approval' | 'approved' | 'rejected' | 'failed'
export type Review = {
  id: number
  status: ReviewStatus
  draft: string | null
  model: string | null
  prompt_version: string | null
  created_by: string
  created_at: string
  error: string | null
  document: { id: number; title: string }
  findings: Finding[]
  approval: Approval | null
}
export type QueueItem = {
  id: number
  status: ReviewStatus
  created_by: string
  created_at: string
  title: string
  flagged: number
  high_severity: number
}
export type AuditEvent = {
  id: number
  at: string
  user: string
  action: string
  detail: Record<string, unknown>
}
export type DecisionInput = {
  decision: 'approve' | 'edit' | 'reject'
  reason?: string
  edited_draft?: string
}

function authorized(token: string): Record<string, string> {
  return { authorization: `Bearer ${token}` }
}

/** Upload a contract, then start its review. Returns the review id. */
export async function uploadAndReview(token: string, file: File): Promise<number> {
  const form = new FormData()
  form.append('file', file)
  const uploaded = await check(
    await fetch('/api/documents', { method: 'POST', headers: authorized(token), body: form }),
  )
  const { document_id } = await uploaded.json()
  const started = await check(
    await fetch('/api/reviews', {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...authorized(token) },
      body: JSON.stringify({ document_id }),
    }),
  )
  return (await started.json()).review_id
}

export async function listReviews(token: string, status?: ReviewStatus): Promise<QueueItem[]> {
  const query = status ? `?status=${status}` : ''
  const response = await fetch(`/api/reviews${query}`, { headers: authorized(token) })
  return (await check(response)).json()
}

export async function getReview(token: string, id: number): Promise<Review> {
  const response = await fetch(`/api/reviews/${id}`, { headers: authorized(token) })
  return (await check(response)).json()
}

export async function decide(token: string, id: number, input: DecisionInput): Promise<Review> {
  const response = await fetch(`/api/reviews/${id}/decision`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', ...authorized(token) },
    body: JSON.stringify(input),
  })
  return (await check(response)).json()
}

export async function listAudit(token: string): Promise<AuditEvent[]> {
  const response = await fetch('/api/audit', { headers: authorized(token) })
  return (await check(response)).json()
}

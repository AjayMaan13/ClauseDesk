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

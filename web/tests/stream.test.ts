import assert from 'node:assert/strict'
import { test } from 'node:test'
import { apply, close, started } from '../src/answer.ts'
import { createParser, type ServerEvent } from '../src/sse.ts'

test('frames split anywhere are reassembled', () => {
  const stream = 'event: token\ndata: {"text":"a\\n\\nb"}\n\nevent: done\ndata: {"ms":1}\n\n'
  for (let size = 1; size <= stream.length; size++) {
    const seen: ServerEvent[] = []
    const feed = createParser((event) => seen.push(event))
    for (let i = 0; i < stream.length; i += size) feed(stream.slice(i, i + size))
    assert.deepEqual(seen, [
      { event: 'token', data: { text: 'a\n\nb' } },
      { event: 'done', data: { ms: 1 } },
    ])
  }
})

const token = { event: 'token', data: { text: 'Yes' } }

test('text is unverified until the verified event', () => {
  let answer = apply(started, token)
  assert.equal(answer.status, 'working')
  answer = apply(answer, {
    event: 'verified',
    data: { status: 'answered', answer: 'Yes [c:1]', citations: [{ id: 1 }] },
  })
  assert.equal(answer.status, 'verified')
  assert.equal(answer.text, 'Yes [c:1]')
})

test('withdrawn, reset, failed and abandoned text is removed', () => {
  const shown = apply(started, token)
  for (const event of ['retracted', 'blocked', 'error']) {
    assert.equal(apply(shown, { event, data: { message: 'no' } }).text, '')
  }
  assert.equal(apply(shown, { event: 'reset', data: {} }).text, '')
  assert.equal(close(shown, 'stopped').text, '')
  assert.equal(close(shown, 'lost').status, 'error')
})

test('closing a finished stream changes nothing', () => {
  const finished = { ...started, status: 'verified' as const, text: 'Yes' }
  assert.equal(close(finished, 'lost'), finished)
})

import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { AuditEvent, Finding } from '../src/api.ts'
import {
  chosenDecision,
  cleanExplanation,
  describeAudit,
  rejectProblem,
  sortFindings,
} from '../src/review.ts'

const finding = (rule_id: string, flagged: boolean, severity: Finding['severity']): Finding => ({
  rule_id,
  verdict: flagged ? 'violation' : 'ok',
  flagged,
  severity,
  chunk_id: null,
  explanation: '',
})

test('flagged findings come first, then the most severe', () => {
  const sorted = sortFindings([
    finding('A', false, 'high'),
    finding('B', true, 'low'),
    finding('C', true, 'high'),
  ])
  assert.deepEqual(
    sorted.map((f) => f.rule_id),
    ['C', 'B', 'A'],
  )
})

test('an unchanged draft is an approval; a changed one is an edit', () => {
  assert.equal(chosenDecision('Hello', 'Hello  '), 'approve')
  assert.equal(chosenDecision('Hello', 'Hello there'), 'edit')
  assert.equal(chosenDecision(null, ''), 'approve')
})

test('a rejection needs a reason', () => {
  assert.notEqual(rejectProblem('   '), null)
  assert.equal(rejectProblem('Cap is too low'), null)
})

test('audit rows are readable', () => {
  const event = (action: string, detail: Record<string, unknown>): AuditEvent => ({
    id: 1,
    at: '',
    user: 'lee',
    action,
    detail,
  })
  assert.equal(describeAudit(event('review_approve', { review_id: 7 })), 'approved the draft (review 7)')
  assert.equal(describeAudit(event('document_uploaded', { document_id: 3 })), 'uploaded a contract (document 3)')
  assert.equal(describeAudit(event('batch_finished', { batch_id: 2 })), 'bulk review finished (batch 2)')
  assert.equal(describeAudit(event('something_new', {})), 'something_new')
})

test('internal clause markers are hidden from explanations', () => {
  assert.equal(cleanExplanation('The right in [c:218] does not satisfy it.'), 'The right in does not satisfy it.')
  assert.equal(cleanExplanation('No markers here.'), 'No markers here.')
})

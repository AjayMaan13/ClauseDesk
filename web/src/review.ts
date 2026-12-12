// Small pure helpers for the review screens (tested in tests/review.test.ts).
import type { AuditEvent, Finding, ReviewStatus } from './api.ts'

export const STATUS_LABELS: Record<ReviewStatus, string> = {
  processing: 'Processing',
  awaiting_approval: 'Needs a decision',
  approved: 'Approved',
  rejected: 'Rejected',
  failed: 'Failed',
}

const SEVERITY_RANK = { high: 0, medium: 1, low: 2 }

/** Flagged findings first, then by severity, then by rule id. */
export function sortFindings(findings: Finding[]): Finding[] {
  return [...findings].sort(
    (a, b) =>
      Number(b.flagged) - Number(a.flagged) ||
      SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity] ||
      a.rule_id.localeCompare(b.rule_id),
  )
}

/** Which decision does the person's edit amount to? */
export function chosenDecision(original: string | null, current: string): 'approve' | 'edit' {
  return current.trim() === (original ?? '').trim() ? 'approve' : 'edit'
}

/** Why the Reject button is not usable yet, or null if it is. */
export function rejectProblem(reason: string): string | null {
  return reason.trim() ? null : 'Say why you are rejecting it.'
}

const ACTIONS: Record<string, string> = {
  document_uploaded: 'uploaded a contract',
  review_started: 'started a review',
  review_ready: 'review finished, waiting for a decision',
  review_failed: 'review failed',
  review_approve: 'approved the draft',
  review_edit: 'edited and approved the draft',
  review_reject: 'rejected the review',
  batch_submitted: 'sent a bulk review to the batch service',
  batch_finished: 'bulk review finished',
  batch_failed: 'bulk review failed',
}

/** One readable line for an audit row. */
export function describeAudit(event: AuditEvent): string {
  const what = ACTIONS[event.action] ?? event.action
  const id = event.detail.review_id ?? event.detail.document_id ?? event.detail.batch_id
  const target = event.detail.review_id
    ? ` (review ${id})`
    : event.detail.document_id
      ? ` (document ${id})`
      : event.detail.batch_id
        ? ` (batch ${id})`
        : ''
  return `${what}${target}`
}

/** The model sometimes leaves internal [c:123] markers in its text. Hide them. */
export function cleanExplanation(text: string): string {
  return text.replace(/\s*\[c:\s*\d+\]/g, '')
}

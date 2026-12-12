import { useCallback, useState } from 'react'
import type { Session } from './api.ts'
import Ask from './Ask.tsx'
import Audit from './Audit.tsx'
import Login from './Login.tsx'
import Reviews from './Reviews.tsx'

const KEY = 'clausedesk-session' // sessionStorage: gone when the tab closes
const REVIEW_ROLES = ['legal', 'procurement'] // only these roles may review contracts

type Tab = 'ask' | 'reviews' | 'audit'

function saved(): Session | null {
  try {
    return JSON.parse(sessionStorage.getItem(KEY) ?? 'null')
  } catch {
    return null
  }
}

export default function App() {
  const [session, setSession] = useState(saved)
  const [tab, setTab] = useState<Tab>('ask')

  const change = useCallback((next: Session | null) => {
    if (next) sessionStorage.setItem(KEY, JSON.stringify(next))
    else sessionStorage.removeItem(KEY)
    setSession(next)
    setTab('ask')
  }, [])
  const expired = useCallback(() => change(null), [change])

  if (!session) return <Login onLogin={change} />
  const canReview = REVIEW_ROLES.includes(session.role)
  const tabs: [Tab, string][] = [['ask', 'Ask'], ...(canReview ? ([['reviews', 'Review'], ['audit', 'Audit']] as [Tab, string][]) : [])]

  return (
    <main>
      <nav>
        <strong>ClauseDesk</strong>
        <span className="muted">
          {session.username} · {session.role}{' '}
          <button className="link" onClick={() => change(null)}>
            Sign out
          </button>
        </span>
      </nav>
      {tabs.length > 1 && (
        <div className="tabs" role="tablist">
          {tabs.map(([name, label]) => (
            <button key={name} role="tab" aria-selected={tab === name} className={tab === name ? 'tab active' : 'tab'} onClick={() => setTab(name)}>
              {label}
            </button>
          ))}
        </div>
      )}
      {tab === 'ask' && <Ask session={session} onExpired={expired} />}
      {tab === 'reviews' && <Reviews session={session} onExpired={expired} />}
      {tab === 'audit' && <Audit session={session} onExpired={expired} />}
    </main>
  )
}

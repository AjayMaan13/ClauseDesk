import { useState } from 'react'
import type { Session } from './api.ts'
import Ask from './Ask.tsx'
import Login from './Login.tsx'

const KEY = 'clausedesk-session' // sessionStorage: gone when the tab closes

function saved(): Session | null {
  try {
    return JSON.parse(sessionStorage.getItem(KEY) ?? 'null')
  } catch {
    return null
  }
}

export default function App() {
  const [session, setSession] = useState(saved)

  function change(next: Session | null) {
    if (next) sessionStorage.setItem(KEY, JSON.stringify(next))
    else sessionStorage.removeItem(KEY)
    setSession(next)
  }

  if (!session) return <Login onLogin={change} />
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
      <Ask session={session} onExpired={() => change(null)} />
    </main>
  )
}

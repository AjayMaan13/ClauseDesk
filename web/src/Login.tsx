import { useState, type FormEvent } from 'react'
import { login, type Session } from './api.ts'

const USERS = [
  ['priya', 'Procurement'],
  ['harper', 'Human Resources'],
  ['lee', 'Legal'],
]

export default function Login({ onLogin }: { onLogin: (session: Session) => void }) {
  const [username, setUsername] = useState('priya')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')

  async function submit(event: FormEvent) {
    event.preventDefault()
    setError('')
    try {
      onLogin(await login(username, password))
    } catch (problem) {
      setError((problem as Error).message)
    }
  }

  return (
    <form className="login card" onSubmit={submit}>
      <h1>ClauseDesk</h1>
      <p className="muted">Demo sign-in. What you can read depends on who you are.</p>
      <label>
        User
        <select value={username} onChange={(e) => setUsername(e.target.value)}>
          {USERS.map(([name, team]) => (
            <option key={name} value={name}>
              {name} ({team})
            </option>
          ))}
        </select>
      </label>
      <label>
        Password
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          autoComplete="current-password"
          required
        />
      </label>
      {error && <p className="error">{error}</p>}
      <button type="submit">Sign in</button>
    </form>
  )
}

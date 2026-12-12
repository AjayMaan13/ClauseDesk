// The side panel that shows the text of a cited chunk.
import type { Chunk } from './api.ts'

export default function SourcePanel({ source, onClose }: { source: Chunk; onClose: () => void }) {
  return (
    <aside className="card">
      <header>
        <h2>{source.title}</h2>
        <button className="link" onClick={onClose}>
          Close
        </button>
      </header>
      <p className="muted">
        {source.section}
        {source.page !== null && ` · page ${source.page}`}
      </p>
      <p className="text">{source.content}</p>
    </aside>
  )
}

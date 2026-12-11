// EventSource can only send GET, so the stream from POST /api/ask is read by hand.

export type ServerEvent = { event: string; data: any }

/** Feed it text as it arrives; frames may be split anywhere. */
export function createParser(onEvent: (event: ServerEvent) => void) {
  let buffer = ''
  return (chunk: string) => {
    buffer += chunk
    const frames = buffer.split('\n\n')
    buffer = frames.pop()!
    for (const frame of frames) {
      let event = 'message'
      let data = ''
      for (const line of frame.split('\n')) {
        if (line.startsWith('event: ')) event = line.slice(7)
        else if (line.startsWith('data: ')) data += line.slice(6)
      }
      if (data) onEvent({ event, data: JSON.parse(data) })
    }
  }
}

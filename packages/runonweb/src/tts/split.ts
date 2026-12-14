const MAX_CHARS = 240

/** Split text into sentence-sized chunks for streaming synthesis. */
export function splitUtterances(text: string, limit: 120 | 240 = MAX_CHARS): string[] {
  const trimmed = text.trim()
  if (!trimmed) return []

  const sentences = trimmed.split(/(?<=[.!?…])\s+|(?<=[。！？])\s*|\n+/).map((s) => s.trim()).filter(Boolean)
  const out: string[] = []

  for (const sentence of sentences) {
    if (sentence.length <= limit) {
      out.push(sentence)
      continue
    }
    const words = sentence.split(/\s+/)
    let buf = ''
    for (const word of words) {
      const next = buf ? `${buf} ${word}` : word
      if (next.length <= limit) {
        buf = next
        continue
      }
      if (buf) out.push(buf)
      // Japanese and other text without spaces may exceed one chunk.
      const chars = Array.from(word)
      let start = 0
      while (chars.length - start > limit) {
        out.push(chars.slice(start, start + limit).join(''))
        start += limit
      }
      buf = chars.slice(start).join('')
    }
    if (buf) out.push(buf)
  }

  return out
}

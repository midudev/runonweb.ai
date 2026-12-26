import type { SpeakChunk } from './types.ts'

/** Encode mono Float32 PCM as a 16-bit WAV Blob. */
export function float32ToWavBlob(samples: Float32Array, sampleRate: number): Blob {
  const pcm = encodePcm(samples)
  return new Blob([wavHeader(pcm.byteLength, sampleRate), pcm], { type: 'audio/wav' })
}

/** Encode as sentences arrive so the whole Float32 recording never needs to be held or copied. */
export async function streamToWavBlob(chunks: AsyncIterable<SpeakChunk>): Promise<Blob> {
  const parts: ArrayBuffer[] = []
  let sampleRate = 24_000
  let size = 0
  for await (const chunk of chunks) {
    const pcm = encodePcm(chunk.audio)
    parts.push(pcm)
    size += pcm.byteLength
    sampleRate = chunk.samplingRate
  }
  return new Blob([wavHeader(size, sampleRate), ...parts], { type: 'audio/wav' })
}

function wavHeader(pcmBytes: number, sampleRate: number): ArrayBuffer {
  const numChannels = 1
  const bytesPerSample = 2
  const blockAlign = numChannels * bytesPerSample
  const buffer = new ArrayBuffer(44)
  const view = new DataView(buffer)

  writeString(view, 0, 'RIFF')
  view.setUint32(4, 36 + pcmBytes, true)
  writeString(view, 8, 'WAVE')
  writeString(view, 12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, numChannels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * blockAlign, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, 8 * bytesPerSample, true)
  writeString(view, 36, 'data')
  view.setUint32(40, pcmBytes, true)
  return buffer
}

function encodePcm(samples: Float32Array): ArrayBuffer {
  const buffer = new ArrayBuffer(samples.length * 2)
  const view = new DataView(buffer)
  let offset = 0
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]!))
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true)
    offset += 2
  }
  return buffer
}

export function concatFloat32(chunks: Float32Array[]): Float32Array {
  const total = chunks.reduce((n, c) => n + c.length, 0)
  const out = new Float32Array(total)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.length
  }
  return out
}

export function toFloat32(data: Float32Array | number[] | ArrayLike<number>): Float32Array {
  return data instanceof Float32Array ? data : new Float32Array(data)
}

function writeString(view: DataView, offset: number, str: string) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i))
  }
}

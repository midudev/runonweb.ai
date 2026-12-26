import { openCache, storeInCache } from '../core/download.ts'

type VoiceModel = { modelId: string }

// Retain decoded styles only while their model lives. Concurrent instances can
// share one download, and later instances can reuse the browser's disk cache.
const styles = new WeakMap<VoiceModel, Map<string, Promise<Float32Array>>>()
const pending = new Map<string, Promise<Float32Array>>()

export function loadVoice(model: VoiceModel, cacheName: string, file: string): Promise<Float32Array> {
  let voices = styles.get(model)
  if (!voices) {
    voices = new Map()
    styles.set(model, voices)
  }

  const cached = voices.get(file)
  if (cached) return cached

  const key = `${cacheName}/${model.modelId}/${file}`
  let request = pending.get(key)
  if (!request) {
    request = fetchVoice(cacheName, model.modelId, file).finally(() => pending.delete(key))
    pending.set(key, request)
  }
  voices.set(file, request)
  request.catch(() => voices.delete(file))
  return request
}

async function fetchVoice(cacheName: string, modelId: string, file: string): Promise<Float32Array> {
  const url = `https://huggingface.co/${modelId}/resolve/main/voices/${file}.bin`
  const cache = await openCache(cacheName)
  try {
    const hit = await cache?.match(url)
    if (hit) {
      const style = new Float32Array(await hit.arrayBuffer())
      if (style.length) return style
    }
  } catch {
    // Replace truncated or unreadable cache entries with a fresh download.
  }

  const res = await fetch(url)
  if (!res.ok) throw new Error(`Voice "${file}" not found (${res.status})`)
  const buffer = await res.arrayBuffer()
  const style = new Float32Array(buffer)
  if (!style.length) throw new Error(`Voice "${file}" is empty`)
  if (cache) void storeInCache(cache, url, buffer, 'application/octet-stream')
  return style
}

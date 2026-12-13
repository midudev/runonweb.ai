import type { ProgressCallback } from './progress.ts'

type DownloadOptions = {
  onProgress?: ProgressCallback
  /** OCR reports the combined bytes as progress. Classify emits both file and progress_total events. */
  progress?: 'file' | 'total' | 'both'
  credentials?: RequestCredentials
}

async function openCache(name: string): Promise<Cache | null> {
  try {
    return typeof caches === 'undefined' ? null : await caches.open(name)
  } catch {
    return null
  }
}

/** Share one cache and progress counters across the parallel downloads of a model. */
export function createModelDownloader(cacheName: string, options: DownloadOptions = {}) {
  const { onProgress, progress = 'file', credentials } = options
  const cachePromise = openCache(cacheName)
  const files = new Map<string, { loaded: number; total?: number }>()

  function report(file: string, loaded: number, total?: number) {
    if (!onProgress) return
    if (progress !== 'total') {
      onProgress({ status: 'progress', file, loaded, total, progress: total ? (loaded / total) * 100 : undefined })
    }
    if (progress === 'file') return

    files.set(file, { loaded, total })
    let sum = 0
    let size: number | undefined = 0
    for (const entry of files.values()) {
      sum += entry.loaded
      size = size === undefined || entry.total === undefined ? undefined : size + entry.total
    }
    onProgress({
      ...(progress === 'total' ? { status: 'progress', file } : { status: 'progress_total' }),
      loaded: sum,
      total: size,
      progress: size ? (sum / size) * 100 : undefined,
    })
  }

  // Omit file for metadata (dictionary, config) that doesn't count towards progress.
  return async function download(url: string, file?: string): Promise<ArrayBuffer> {
    const cache = await cachePromise
    const hit = await cache?.match(url).catch(() => undefined)
    if (hit) {
      const buffer = await hit.arrayBuffer()
      if (file) report(file, buffer.byteLength, buffer.byteLength)
      return buffer
    }

    const response = await fetch(url, { credentials })
    if (!response.ok) throw new Error(`Could not load ${file ?? url} (${response.status})`)
    const buffer = file
      ? await readWithProgress(response, onProgress && ((loaded, total) => report(file, loaded, total)))
      : await response.arrayBuffer()
    if (file) report(file, buffer.byteLength, buffer.byteLength)

    // A full cache or private browsing must not prevent using the downloaded model.
    if (cache) {
      const headers = {
        'content-length': String(buffer.byteLength),
        'content-type': response.headers.get('content-type') ?? 'application/octet-stream',
      }
      void cache.put(url, new Response(buffer, { headers })).catch(() => undefined)
    }
    return buffer
  }
}

async function readWithProgress(
  response: Response,
  update?: (loaded: number, total?: number) => void
): Promise<ArrayBuffer> {
  if (!response.body) return response.arrayBuffer()
  const length = Number(response.headers.get('content-length'))
  const total = Number.isSafeInteger(length) && length > 0 ? length : undefined
  // Preallocate large weights even without a progress callback to avoid a second full-size copy.
  if (!total && !update) return response.arrayBuffer()
  let bytes = new Uint8Array(total ?? 0)
  let loaded = 0
  let lastEmit = performance.now()
  update?.(0, total)
  const reader = response.body.getReader()
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    const end = loaded + value.byteLength
    if (end > bytes.byteLength) {
      const grown = new Uint8Array(Math.max(bytes.byteLength * 2, end))
      grown.set(bytes.subarray(0, loaded))
      bytes = grown
    }
    bytes.set(value, loaded)
    loaded = end
    if (update && loaded !== total) {
      const now = performance.now()
      if (now - lastEmit >= 32) {
        lastEmit = now
        update(loaded, total && loaded < total ? total : undefined)
      }
    }
  }
  return loaded === bytes.byteLength ? bytes.buffer : bytes.slice(0, loaded).buffer
}

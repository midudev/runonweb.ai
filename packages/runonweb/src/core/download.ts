import type { ProgressCallback } from './progress.ts'

type DownloadOptions = {
  onProgress?: ProgressCallback
  /** OCR reports the combined bytes as progress. Classify emits both file and progress_total events. */
  progress?: 'file' | 'total' | 'both'
  credentials?: RequestCredentials
}

export async function openCache(name: string): Promise<Cache | null> {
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
      onProgress({
        status: 'progress',
        file,
        loaded,
        total,
        progress: total ? (loaded / total) * 100 : undefined,
      })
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
    const update =
      file && onProgress ? (loaded: number, total?: number) => report(file, loaded, total) : undefined
    const key = JSON.stringify([cacheName, credentials, url])
    const buffer = await new Promise<ArrayBuffer>((resolve, reject) => {
      const reader = { file, update, resolve, reject }
      const existing = transfers.get(key)
      if (existing) {
        existing.add(reader)
        return
      }
      const readers = new Set([reader])
      transfers.set(key, readers)
      void transfer(key, readers, cachePromise, url, credentials)
    })
    update?.(buffer.byteLength, buffer.byteLength)
    return buffer
  }
}

type Update = (loaded: number, total?: number) => void
type Reader = {
  file?: string
  update?: Update
  resolve: (buffer: ArrayBuffer) => void
  reject: (error: unknown) => void
}

// Only in-flight reads are shared. Do not retain weights beyond the cache write.
const transfers = new Map<string, Set<Reader>>()

async function transfer(
  key: string,
  readers: Set<Reader>,
  cachePromise: Promise<Cache | null>,
  url: string,
  credentials?: RequestCredentials,
): Promise<void> {
  try {
    const cache = await cachePromise
    let buffer: ArrayBuffer | undefined
    try {
      const hit = await cache?.match(url)
      buffer = await hit?.arrayBuffer()
    } catch {
      // A cached body can fail while being read. Replace it on a successful fetch.
    }
    if (!buffer) {
      const response = await fetch(url, { credentials })
      if (!response.ok) {
        for (const reader of readers) {
          reader.reject(new Error(`Could not load ${reader.file ?? url} (${response.status})`))
        }
        return
      }
      const update: Update = (loaded, total) => {
        for (const reader of [...readers]) {
          try {
            reader.update?.(loaded, total)
          } catch (error) {
            readers.delete(reader)
            reader.reject(error)
            if (!readers.size) throw error
          }
        }
      }
      // Another instance can subscribe to progress after the response has started.
      buffer = [...readers].some((reader) => reader.file)
        ? await readWithProgress(response, update)
        : await response.arrayBuffer()
      if (cache) void storeInCache(cache, url, buffer, response.headers.get('content-type'))
    }

    // OCR detaches weights and Bergamot transfers them to a worker. Make one
    // independent copy per extra caller, leaving the single-reader path zero-copy.
    let remaining = readers.size
    for (const reader of readers) {
      try {
        reader.resolve(--remaining ? buffer.slice(0) : buffer)
      } catch (error) {
        // A failed allocation for a large copy must not discard the original.
        reader.reject(error)
      }
    }
  } catch (error) {
    for (const reader of readers) reader.reject(error)
  } finally {
    transfers.delete(key)
  }
}

export async function storeInCache(cache: Cache, url: string, buffer: ArrayBuffer, type: string | null) {
  try {
    const headers = {
      'content-length': String(buffer.byteLength),
      'content-type': type ?? 'application/octet-stream',
    }
    await cache.put(url, new Response(buffer, { headers }))
  } catch {
    // A full cache or private browsing must not prevent using the downloaded model.
  }
}

async function readWithProgress(response: Response, update: Update): Promise<ArrayBuffer> {
  if (!response.body) return response.arrayBuffer()
  const length = Number(response.headers.get('content-length'))
  const total = Number.isSafeInteger(length) && length > 0 ? length : undefined
  // Preallocate large weights even without a progress callback to avoid a second full-size copy.
  let bytes = total ? new Uint8Array(total) : undefined
  const extra: Uint8Array[] = []
  let loaded = 0
  let lastEmit = performance.now()
  const reader = response.body.getReader()
  try {
    update(0, total)
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      const end = loaded + value.byteLength
      if (bytes && end <= bytes.byteLength) {
        bytes.set(value, loaded)
      } else {
        if (bytes) {
          extra.push(bytes.subarray(0, loaded))
          bytes = undefined
        }
        extra.push(value)
      }
      loaded = end
      if (loaded !== total) {
        const now = performance.now()
        if (now - lastEmit >= 32) {
          lastEmit = now
          update(loaded, total && loaded < total ? total : undefined)
        }
      }
    }
  } catch (error) {
    void reader.cancel(error).catch(() => undefined)
    throw error
  } finally {
    reader.releaseLock()
  }

  if (bytes) return loaded === bytes.byteLength ? bytes.buffer : bytes.slice(0, loaded).buffer
  // Unknown or inaccurate lengths: join the streamed chunks only once.
  const result = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of extra) {
    result.set(chunk, offset)
    offset += chunk.byteLength
  }
  return result.buffer
}

import type { ProgressCallback } from '../core/index.ts'
import { TRANSLATE_CACHE_NAME } from '../core/cache.ts'
import { createModelDownloader } from '../core/download.ts'
import { PAIRS, RUNTIME_CDN, type PairEntry } from './registry.ts'

/**
 * Default weights location: the runonweb mirror of Mozilla's Firefox Translations models on the
 * Hugging Face Hub (MPL-2.0). Layout: `<modelPath><from>-<to>/<file>?rev=<revision>`.
 * Self-host by pointing `modelPath` at a folder produced by `scripts/translate-models.mjs`.
 */
export const DEFAULT_MODEL_PATH = 'https://huggingface.co/midudev/firefox-translations/resolve/main/'

export type BergamotOptions = {
  /** Base URL of the model files. Default: Hugging Face mirror. */
  modelPath?: string
  /** Base URL of `bergamot-translator-worker.{js,wasm}`. Default: jsDelivr. */
  runtimePath?: string
  onProgress?: ProgressCallback
}

export type Route = PairEntry[]

function normalize(code: string): string {
  const c = code.trim()
  if (/^zh[-_]hans$/i.test(c) || /^zh[-_]cn$/i.test(c)) return 'zh'
  if (/^zh[-_]hant$/i.test(c) || /^zh[-_]tw$/i.test(c)) return 'zh-Hant'
  return c.toLowerCase().split(/[-_]/)[0] ?? c
}

/** Resolve a language pair to one direct model, or two models pivoting through English. */
export function resolveRoute(from: string, to: string): Route | null {
  const src = normalize(from)
  const tgt = normalize(to)
  if (src === tgt) return null
  const direct = PAIRS[`${src}-${tgt}`]
  if (direct) return [direct]
  const outbound = PAIRS[`${src}-en`]
  const inbound = PAIRS[`en-${tgt}`]
  if (outbound && inbound) return [outbound, inbound]
  return null
}

/** True when `from → to` can be served, directly or via English. */
export function hasPair(from: string, to: string): boolean {
  return resolveRoute(from, to) !== null
}

function keyOf(entry: PairEntry): string {
  return `${entry.from}-${entry.to}`
}

/** Relative paths are resolved against the page, since the Blob worker has no usable base URL. */
function absolute(base: string): string {
  const withSlash = base.endsWith('/') ? base : `${base}/`
  if (/^[a-z]+:/i.test(withSlash)) return withSlash
  const origin = typeof location !== 'undefined' ? location.href : 'http://localhost/'
  return new URL(withSlash, origin).href
}

function joinUrl(base: string, path: string): string {
  return base + path
}

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void }

/**
 * Bergamot (Marian NMT compiled to WASM) running in a Web Worker, fed with Firefox Translations
 * models. One instance can hold several language pairs.
 */
export class BergamotEngine {
  #modelPath: string
  #runtimePath: string
  #onProgress?: ProgressCallback
  #worker: Worker | null = null
  #workerUrl: string | null = null
  #ready: Promise<void> | null = null
  #pending = new Map<number, Pending>()
  #nextId = 1
  #loaded = new Map<string, Promise<void>>()
  #hasModels = false

  constructor(options: BergamotOptions = {}) {
    this.#modelPath = absolute(options.modelPath ?? DEFAULT_MODEL_PATH)
    this.#runtimePath = absolute(options.runtimePath ?? RUNTIME_CDN)
    this.#onProgress = options.onProgress
  }

  get modelPath(): string {
    return this.#modelPath
  }

  get loaded(): boolean {
    return this.#hasModels
  }

  #call<T>(name: string, args?: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    const worker = this.#worker
    if (!worker) return Promise.reject(new Error('Translator has been disposed'))
    const id = this.#nextId++
    return new Promise<T>((resolve, reject) => {
      this.#pending.set(id, { resolve: resolve as (v: unknown) => void, reject })
      try {
        worker.postMessage({ id, name, args }, transfer)
      } catch (error) {
        this.#pending.delete(id)
        reject(error)
      }
    })
  }

  /** Boot the worker and instantiate the WASM runtime. Idempotent. */
  init(): Promise<void> {
    if (this.#ready) return this.#ready
    const ready = Promise.resolve().then(async () => {
      if (this.#ready !== ready) throw new Error('Translator disposed')
      this.#onProgress?.({ status: 'loading', progress: 0 })
      const { WORKER_SOURCE } = await import('./worker.ts')
      if (this.#ready !== ready) throw new Error('Translator disposed')
      this.#workerUrl = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: 'text/javascript' }))
      const worker = new Worker(this.#workerUrl)
      this.#worker = worker

      worker.addEventListener('message', (event: MessageEvent) => {
        const { id, result, error } = event.data as {
          id: number
          result?: unknown
          error?: { name?: string; message?: string; stack?: string }
        }
        const pending = this.#pending.get(id)
        if (!pending) return
        this.#pending.delete(id)
        if (error) {
          const err = new Error(error.message ?? 'Worker error')
          if (error.name) err.name = error.name
          if (error.stack) err.stack = error.stack
          pending.reject(err)
        } else {
          pending.resolve(result)
        }
      })
      // The worker owns all the loaded pairs. After a crash even the successful
      // loads are stale, so the next request must start with a fresh runtime.
      worker.addEventListener('error', (event: ErrorEvent) => {
        if (this.#worker === worker) this.#reset(new Error(event.message || 'Translation worker crashed'))
      })
      worker.addEventListener('messageerror', () => {
        if (this.#worker === worker) this.#reset(new Error('Could not read translation worker response'))
      })

      await this.#call<boolean>('init', { runtimePath: this.#runtimePath })
    }).catch((err) => {
      if (this.#ready === ready) this.dispose()
      throw err
    })
    this.#ready = ready
    return ready
  }

  #fileUrl(entry: PairEntry, name: string): string {
    return joinUrl(this.#modelPath, `${keyOf(entry)}/${name}?rev=${encodeURIComponent(entry.revision)}`)
  }

  async #loadEntry(entry: PairEntry): Promise<void> {
    const key = keyOf(entry)
    const existing = this.#loaded.get(key)
    if (existing) return existing

    const promise = (async () => {
      const f = entry.files
      const vocabNames = f.vocab ? [f.vocab] : [f.srcvocab!, f.trgvocab!]
      const download = createModelDownloader(TRANSLATE_CACHE_NAME, {
        onProgress: this.#onProgress,
        credentials: 'omit',
      })
      const ready = this.init()
      const [, [model, lex, ...vocabs]] = await Promise.all([
        ready,
        Promise.all([f.model, f.lex, ...vocabNames].map((name) => download(this.#fileUrl(entry, name), name))),
      ])
      if (this.#ready !== ready) throw new Error('Translator disposed')
      this.#onProgress?.({ status: 'loading', file: key })
      await this.#call<boolean>('loadModel', { key, modelName: f.model, model, lex, vocabs }, [model, lex, ...vocabs])
    })()

    this.#loaded.set(key, promise)
    promise.catch(() => {
      if (this.#loaded.get(key) === promise) this.#loaded.delete(key)
    })
    return promise
  }

  /** Download (or read from cache) and instantiate every model needed for `from → to`. */
  async load(from: string, to: string): Promise<Route> {
    const route = resolveRoute(from, to)
    if (!route) {
      throw new Error(
        `No Firefox Translations model for ${from} → ${to}. See PAIRS in 'runonweb/translate' for the supported pairs.`
      )
    }
    // Validate before starting the weight downloads in parallel with init().
    if (typeof Worker === 'undefined' || typeof Blob === 'undefined') {
      throw new Error('runonweb/translate needs a browser with Web Workers')
    }
    await Promise.all(route.map((entry) => this.#loadEntry(entry)))
    if (!this.#worker) throw new Error('Translator disposed')
    this.#hasModels = true
    this.#onProgress?.({ status: 'ready', progress: 100 })
    return route
  }

  /** Translate with a route returned by load(). */
  async translate(route: Route, texts: string[], options: { html?: boolean } = {}): Promise<string[]> {
    return this.#call<string[]>('translate', { route: route.map(keyOf), texts, html: options.html ?? false })
  }

  /** Free a pair from WASM memory. */
  async unload(from: string, to: string): Promise<void> {
    const route = resolveRoute(from, to) ?? []
    for (const entry of route) {
      const key = keyOf(entry)
      if (!this.#loaded.has(key)) continue
      this.#loaded.delete(key)
      if (!this.#loaded.size) this.#hasModels = false
      await this.#call('freeModel', { key })
    }
  }

  dispose(): void {
    this.#reset(new Error('Translator disposed'))
  }

  #reset(err: Error): void {
    const worker = this.#worker
    this.#worker = null
    this.#ready = null
    this.#loaded.clear()
    this.#hasModels = false
    for (const p of this.#pending.values()) p.reject(err)
    this.#pending.clear()
    worker?.terminate()
    if (this.#workerUrl) URL.revokeObjectURL(this.#workerUrl)
    this.#workerUrl = null
  }
}

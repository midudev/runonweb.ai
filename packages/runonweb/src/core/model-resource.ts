import type { LoadedPipeline } from './pipeline.ts'
import type { ProgressCallback } from './progress.ts'

type Session<T> = {
  loading?: Promise<void>
  value?: T
  users: number
}

/**
 * Each instance owns one session. A dispose detaches it immediately, but the
 * last user releases it only once loading and any outstanding work finish.
 * A new load never joins a detached session, even if it is still starting.
 */
export class ModelResource<T extends object> {
  #session: Session<T> = { users: 0 }
  #create: () => Promise<T>
  #release: (value: T) => void | Promise<void>

  constructor(create: () => Promise<T>, release: (value: T) => void | Promise<void>) {
    this.#create = create
    this.#release = release
  }

  get current(): T | null {
    return this.#session.value ?? null
  }

  async load(onReady?: () => void): Promise<void> {
    const session = this.#session
    if (session.value) return
    if (session.loading) return session.loading

    // Register before invoking user callbacks, which can themselves call load or dispose.
    session.loading = Promise.resolve()
      .then(this.#create)
      .then((value) => {
        session.value = value
        if (session === this.#session) onReady?.()
        else this.#releaseIfIdle(session)
      })
    try {
      await session.loading
    } catch (error) {
      if (session === this.#session) this.dispose()
      throw error
    } finally {
      session.loading = undefined
    }
  }

  // Capture the session before awaiting the instance's public load() method.
  async acquire(loading: Promise<void>) {
    const session = this.#session
    session.users++
    const release = () => {
      session.users--
      this.#releaseIfIdle(session)
    }
    try {
      await loading
      if (!session.value) throw new Error('Model failed to load')
      return { value: session.value, release }
    } catch (error) {
      release()
      throw error
    }
  }

  async run<R>(loading: Promise<void>, use: (value: T) => Promise<R>): Promise<R> {
    const { value, release } = await this.acquire(loading)
    try {
      return await use(value)
    } finally {
      release()
    }
  }

  dispose(): void {
    const session = this.#session
    this.#session = { users: 0 }
    this.#releaseIfIdle(session)
  }

  #releaseIfIdle(session: Session<T>): void {
    if (session === this.#session || session.users || !session.value) return
    const value = session.value
    session.value = undefined
    void releaseModel(() => this.#release(value))
  }
}

export function pipelineResource(create: () => Promise<LoadedPipeline>) {
  return new ModelResource(create, ({ pipe }) => pipe.dispose?.())
}

// Loading the tokenizer/processor can fail while a much larger model is still
// arriving. Propagate that error immediately, then release any orphaned model.
export async function loadModelPair<M extends { dispose?: () => unknown }, P>(
  model: Promise<M>,
  processor: Promise<P>,
): Promise<[M, P]> {
  try {
    return await Promise.all([model, processor])
  } catch (error) {
    void model.then(
      (value) => releaseModel(() => value.dispose?.()),
      () => undefined,
    )
    throw error
  }
}

// A caller can throw in the last progress notification before ownership passes
// to the instance. Free the just-created session in that case as well.
export function notifyReady(onProgress: ProgressCallback | undefined, dispose: () => unknown) {
  try {
    onProgress?.({ status: 'ready', progress: 100 })
  } catch (error) {
    void releaseModel(dispose)
    throw error
  }
}

async function releaseModel(dispose: () => unknown) {
  try {
    await dispose()
  } catch (error) {
    console.warn('[runonweb] Failed to release a model', error)
  }
}

type Batch = {
  path?: string
  ready: Promise<void>
  done: Promise<void>
  release: () => void
  active: number
}

let tail: Batch | undefined

// Transformers.js reads its global env several times during a load. Keep consecutive
// loads from the same source parallel, but wait for all of them before changing it.
export async function withModelSource<T>(
  env: typeof import('@huggingface/transformers').env,
  path: string | undefined,
  load: () => Promise<T>,
): Promise<T> {
  if (!tail || tail.path !== path) {
    let release!: () => void
    const done = new Promise<void>((resolve) => {
      release = resolve
    })
    tail = { path, ready: tail?.done ?? Promise.resolve(), done, release, active: 0 }
  }

  const batch = tail
  batch.active++
  await batch.ready
  try {
    env.allowLocalModels = Boolean(path)
    env.allowRemoteModels = !path
    if (path) env.localModelPath = path
    return await load()
  } finally {
    if (--batch.active === 0) {
      if (tail === batch) tail = undefined
      batch.release()
    }
  }
}

/** Snippets shared by /docs and /llms-full.txt. */
export const PATTERN_SNIPPET = `import { TextEmbedder } from 'runonweb/embed'

const model = new TextEmbedder({ onProgress: console.log })
try {
  await model.load()
  const { dimensions } = await model.embed('Hello from the browser')
  console.log(dimensions) // 384
} finally {
  model.dispose()
}`

export const CORE_SNIPPET = `import { isWebGPUAvailable, resolveDevice } from 'runonweb/core'

const ok = await isWebGPUAvailable()
const device = await resolveDevice() // 'webgpu' | 'wasm'`

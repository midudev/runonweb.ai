import assert from 'node:assert/strict'
import { test, onTestFinished } from 'bun:test'
import { CACHE_NAME, listCachedModels } from '../src/core/index.ts'

test('counts unknown sizes by streaming without cloning large files or reading known sizes', async () => {
  const previous = globalThis.caches
  onTestFinished(() => {
    if (previous === undefined) delete globalThis.caches
    else globalThis.caches = previous
  })
  const base = 'https://huggingface.co/example/model/resolve/main/'
  const unknown = new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(new Uint8Array(20))
        controller.enqueue(new Uint8Array(22))
        controller.close()
      },
    }),
  )
  unknown.clone = () => {
    throw new Error('Unexpected clone')
  }
  const known = new Response('weights', { headers: { 'content-length': '7' } })
  const entries = new Map([
    [base + 'model.onnx', unknown],
    [base + 'config.json', known],
  ])
  globalThis.caches = {
    has: async (name) => name === CACHE_NAME,
    open: async () => ({
      keys: async () => Array.from(entries.keys(), (url) => new Request(url)),
      match: async (req) => entries.get(req.url),
    }),
  }
  const [model] = await listCachedModels()
  assert.equal(model.id, 'example/model')
  assert.equal(model.bytes, 49)
  assert.equal(known.bodyUsed, false)
  assert.equal(unknown.body.locked, false)
})

import assert from 'node:assert/strict'
import { afterEach, mock, spyOn, test } from 'bun:test'
import { streamSupertonic } from '../src/tts/supertonic.ts'

const originalCaches = globalThis.caches
afterEach(() => {
  mock.restore()
  if (originalCaches === undefined) delete globalThis.caches
  else globalThis.caches = originalCaches
})

function session(modelId) {
  return {
    modelId,
    pipe: async (_text, options) => ({ audio: options.speaker_embeddings }),
  }
}
async function style(model, voice = 'st_f1') {
  const [chunk] = await Array.fromAsync(streamSupertonic(model, 'Hi', voice, 1, 'en'))
  return Array.from(chunk.audio)
}

test('voice styles deduplicate in-flight downloads, repair unreadable entries and respect a cache clear', async () => {
  const a = session('example/styles')
  const b = session('example/styles')
  const url = 'https://huggingface.co/example/styles/resolve/main/voices/F1.bin'
  const entries = new Map([[url, new Response(Uint8Array.of(1, 2, 3))]])
  globalThis.caches = {
    open: async () => ({
      match: async (key) => entries.get(key)?.clone(),
      put: async (key, res) => entries.set(key, res),
    }),
  }
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => new Response(new Float32Array([1])))
  const values = await Promise.all([style(a), style(b, 'F1')])
  assert.deepEqual(values, [[1], [1]])
  assert.equal(fetch.mock.calls.length, 1)
  assert.equal(entries.get(url).headers.get('content-length'), '4')
  assert.deepEqual(await style(session('example/styles')), [1])
  assert.equal(fetch.mock.calls.length, 1)
  entries.clear()
  fetch.mockImplementation(async () => new Response(new Float32Array([2])))
  assert.deepEqual(await style(a), [1])
  assert.deepEqual(await style(session('example/styles')), [2])
})

test('failed voice requests preserve the error and can be retried on the same session', async () => {
  const model = session('example/failed')
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => new Response(null, { status: 404 }))
  await assert.rejects(style(model), /Voice "F1" not found \(404\)/)
  fetch.mockImplementation(async () => new Response(new Float32Array([2])))
  assert.deepEqual(await style(model), [2])
})

import assert from 'node:assert/strict'
import { afterEach, test, mock, spyOn } from 'bun:test'
import { createModelDownloader } from '../src/core/download.ts'

afterEach(() => mock.restore())

const url = 'https://example.test/model.bin'
const originalCaches = globalThis.caches
afterEach(() => {
  if (originalCaches === undefined) delete globalThis.caches
  else globalThis.caches = originalCaches
})

function stream(length) {
  const headers = length ? { 'content-length': String(length) } : {}
  return new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(Uint8Array.of(1, 2))
      controller.enqueue(Uint8Array.of(3, 4))
      controller.close()
    },
  }), { headers })
}

for (const length of [undefined, 1, 4, 8]) {
  test(`returns exact bytes and corrects the final size for content-length ${length}`, async () => {
    let time = 0
    spyOn(performance, 'now').mockImplementation(() => (time += 33))
    spyOn(globalThis, 'fetch').mockImplementation(async () => stream(length))
    const events = []
    const download = createModelDownloader('models', { onProgress: (event) => events.push(event) })
    assert.deepEqual(new Uint8Array(await download(url, 'file')), Uint8Array.of(1, 2, 3, 4))
    const middle = events.find((event) => event.loaded === 2)
    assert.equal(middle.progress, length >= 2 ? (2 / length) * 100 : undefined)
    assert.deepEqual(events.at(-1), { status: 'progress', file: 'file', loaded: 4, total: 4, progress: 100 })
  })
}

test('throttles intermediate events but always reports completion', async () => {
  spyOn(performance, 'now').mockImplementation(() => 10)
  spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  const events = []
  const download = createModelDownloader('models', { onProgress: (event) => events.push(event.loaded) })
  await download(url, 'file')
  assert.deepEqual(events, [0, 4])
})

test('reuses one cache and reads the saved bytes offline with the actual content-length', async () => {
  const entries = new Map()
  const open = mock(async () => ({
    match: async (key) => entries.get(key)?.clone(),
    put: async (key, response) => entries.set(key, response),
  }))
  globalThis.caches = { open }
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => stream())
  const events = []
  const download = createModelDownloader('translate', { credentials: 'omit', onProgress: (e) => events.push(e) })
  const buffer = await download(url, 'model')
  const cached = await download(url, 'model')
  assert.deepEqual(cached, buffer)
  assert.equal(entries.get(url).headers.get('content-length'), '4')
  assert.deepEqual(open.mock.calls, [['translate']])
  assert.deepEqual(fetch.mock.calls, [[url, { credentials: 'omit' }]])
  assert.equal(events.at(-1).progress, 100)
})

test('keeps metadata out of the OCR and classifier totals', async () => {
  spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('metadata'))
  globalThis.caches = {
    open: async () => ({
      match: async (key) => key === url ? undefined : stream(4),
      put: async () => {},
    }),
  }
  for (const progress of ['total', 'both']) {
    const events = []
    const download = createModelDownloader('models', { progress, onProgress: (e) => events.push(e) })
    assert.equal(new TextDecoder().decode(await download(url)), 'metadata')
    assert.deepEqual(events, [])
    await download(url + '/a', 'a')
    await download(url + '/b', 'b')
    if (progress === 'total') {
      assert.deepEqual(events.at(-1), { status: 'progress', file: 'b', loaded: 8, total: 8, progress: 100 })
    } else {
      assert.deepEqual(events.at(-2), { status: 'progress', file: 'b', loaded: 4, total: 4, progress: 100 })
      assert.deepEqual(events.at(-1), { status: 'progress_total', loaded: 8, total: 8, progress: 100 })
    }
  }
})

test('cache access and quota errors do not prevent downloads', async () => {
  const fail = async () => { throw new Error('Storage unavailable') }
  spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  for (const open of [fail, async () => ({ match: fail, put: fail })]) {
    globalThis.caches = { open }
    const download = createModelDownloader('models')
    assert.deepEqual(new Uint8Array(await download(url, 'model')), Uint8Array.of(1, 2, 3, 4))
  }
})

test('does not cache failed responses or interrupted streams', async () => {
  const put = mock()
  globalThis.caches = { open: async () => ({ match: async () => undefined, put }) }
  const download = createModelDownloader('models', { onProgress: () => {} })
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => new Response(null, { status: 404 }))
  await assert.rejects(download(url, 'model'), /model.*404/)
  fetch.mockImplementation(async () => new Response(new ReadableStream({
    start(controller) { controller.error(new Error('Interrupted')) },
  })))
  await assert.rejects(download(url, 'model'), /Interrupted/)
  assert.equal(put.mock.calls.length, 0)
})

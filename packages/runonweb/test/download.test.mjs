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

test('replaces unreadable cached weights and reuses the repaired entry offline', async () => {
  let entry = new Response(
    new ReadableStream({
      start(controller) {
        controller.error(new Error('Cache read failed'))
      },
    }),
  )
  const put = mock(async (_key, response) => {
    entry = response
  })
  globalThis.caches = { open: async () => ({ match: async () => entry, put }) }
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  const download = createModelDownloader('models')
  for (let i = 0; i < 2; i++) {
    assert.deepEqual(new Uint8Array(await download(url, 'model')), Uint8Array.of(1, 2, 3, 4))
  }
  assert.equal(fetch.mock.calls.length, 1)
  assert.equal(put.mock.calls.length, 1)
})

test('a progress callback error on a cache hit never triggers a download', async () => {
  globalThis.caches = { open: async () => ({ match: async () => stream(4) }) }
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  const download = createModelDownloader('models', {
    onProgress() {
      throw new Error('Stopped')
    },
  })
  await assert.rejects(download(url, 'model'), /Stopped/)
  assert.equal(fetch.mock.calls.length, 0)
})

test('simultaneous callers share the transfer and get independently transferable buffers', async () => {
  const put = mock(async () => {})
  const match = mock(async () => undefined)
  globalThis.caches = { open: async () => ({ match, put }) }
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  const a = []
  const b = []
  const left = createModelDownloader('models', { onProgress: (e) => a.push(e) })
  const right = createModelDownloader('models', { onProgress: (e) => b.push(e), progress: 'both' })
  const [one, two, three] = await Promise.all([left(url, 'a'), right(url, 'b'), right(url)])
  assert.equal(fetch.mock.calls.length, 1)
  assert.equal(put.mock.calls.length, 1)
  assert.equal(a[0].file, 'a')
  assert.equal(b[0].file, 'b')
  assert.equal(a.at(-1).progress, 100)
  assert.equal(b.at(-1).status, 'progress_total')
  assert.equal(b.at(-1).loaded, 4)
  structuredClone(one, { transfer: [one] })
  new Uint8Array(two)[0] = 100
  assert.deepEqual(new Uint8Array(three), Uint8Array.of(1, 2, 3, 4))
})

test('in-flight requests stay separate by credentials and cache, and never persist after completion', async () => {
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  const a = createModelDownloader('models')
  const b = createModelDownloader('models', { credentials: 'omit' })
  const c = createModelDownloader('other')
  await Promise.all([a(url), b(url), c(url)])
  await a(url)
  assert.equal(fetch.mock.calls.length, 4)
})

test('a failing progress callback rejects only its own transfer and leaves the other observer intact', async () => {
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  const fail = createModelDownloader('models', {
    onProgress() {
      throw new Error('Bad observer')
    },
  })
  const events = []
  const other = createModelDownloader('models', { onProgress: (e) => events.push(e) })
  const [, file] = await Promise.all([assert.rejects(fail(url, 'a'), /Bad observer/), other(url, 'b')])
  assert.equal(fetch.mock.calls.length, 1)
  assert.equal(events.at(-1).progress, 100)
  assert.equal(file.byteLength, 4)
})

test('a failed shared transfer can be retried immediately, with each caller receiving its own filename', async () => {
  const fetch = spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(new Response(null, { status: 404 }))
    .mockImplementation(async () => stream(4))
  const download = createModelDownloader('models')
  await Promise.all([
    assert.rejects(download(url, 'left'), /left.*404/),
    assert.rejects(download(url, 'right'), /right.*404/),
  ])
  assert.equal((await download(url, 'retry')).byteLength, 4)
  assert.equal(fetch.mock.calls.length, 2)
})

test('a storage exception while reading or writing does not block a usable network response', async () => {
  const fail = () => {
    throw new Error('Cache unavailable')
  }
  globalThis.caches = { open: async () => ({ match: fail, put: fail }) }
  spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  const download = createModelDownloader('models')
  assert.equal((await download(url, 'a')).byteLength, 4)
})

test('after the last observer aborts, its immediate retry starts a new stream', async () => {
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => stream(4))
  let cancel = true
  const download = createModelDownloader('models', {
    onProgress() {
      if (cancel) {
        cancel = false
        throw new DOMException('Stopped', 'AbortError')
      }
    },
  })
  const retry = await download(url, 'file').catch((error) => {
    assert.equal(error.name, 'AbortError')
    return download(url, 'file')
  })
  assert.equal(fetch.mock.calls.length, 2)
  assert.equal(retry.byteLength, 4)
})

test('a late progress listener receives the remaining updates even when the first caller has no listener', async () => {
  const started = Promise.withResolvers()
  let controller
  let now = 0
  spyOn(performance, 'now').mockImplementation(() => now)
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(
    async () =>
      new Response(
        new ReadableStream({
          start(c) {
            controller = c
          },
          pull() {
            started.resolve()
          },
        }),
        { headers: { 'content-length': '4' } },
      ),
  )
  const first = createModelDownloader('models')(url, 'a')
  await started.promise
  await Bun.sleep(0)
  const events = []
  const second = createModelDownloader('models', { onProgress: (e) => events.push(e.loaded) })(url, 'b')
  now += 50
  controller.enqueue(Uint8Array.of(1, 2))
  controller.enqueue(Uint8Array.of(3, 4))
  controller.close()
  const buffers = await Promise.all([first, second])
  assert.equal(fetch.mock.calls.length, 1)
  assert.deepEqual(buffers[0], buffers[1])
  assert.deepEqual(events, [2, 4])
})

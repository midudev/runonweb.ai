import assert from 'node:assert/strict'
import { test, afterEach, mock, spyOn } from 'bun:test'
import { Translator } from '../src/translate/index.ts'

const originalWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker')
afterEach(() => {
  mock.restore()
  if (originalWorker) Object.defineProperty(globalThis, 'Worker', originalWorker)
  else delete globalThis.Worker
})

function mockWorkers(handle) {
  const workers = []
  class TestWorker extends EventTarget {
    terminated = false
    calls = []
    constructor() {
      super()
      workers.push(this)
    }
    postMessage({ name, id, args }) {
      this.calls.push(name)
      if (handle?.(this, name, args) === false) return
      const result = name === 'translate' ? args.texts : true
      queueMicrotask(() => this.dispatchEvent(new MessageEvent('message', { data: { id, result } })))
    }
    terminate() {
      this.terminated = true
    }
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: TestWorker })
  spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('weights'))
  return workers
}

for (const event of ['error', 'messageerror']) {
  test(`reinitializes after a worker ${event} and ignores late events from the old worker`, async () => {
    const workers = mockWorkers((worker, name) => {
      if (worker === workers[0] && name === 'translate') {
        queueMicrotask(() => worker.dispatchEvent(new Event(event)))
        return false
      }
    })
    const translator = new Translator()
    try {
      await translator.load()
      const results = await Promise.allSettled([translator.translate('one'), translator.translate('two')])
      assert.ok(results.every((r) => r.status === 'rejected' && /worker/i.test(r.reason.message)))
      assert.equal(workers[0].terminated, true)
      assert.equal(translator.device, null)
      assert.deepEqual(await translator.translate('three'), { text: 'three' })
      assert.deepEqual(workers[1].calls, ['init', 'loadModel', 'translate'])
      workers[0].dispatchEvent(new Event('error'))
      assert.deepEqual(await translator.translate('four'), { text: 'four' })
      assert.equal(workers.length, 2)
    } finally {
      translator.dispose()
    }
  })
}

test('an error during init rejects all waiting pairs and the next call can retry', async () => {
  const workers = mockWorkers((worker, name) => {
    if (worker === workers[0] && name === 'init') {
      queueMicrotask(() => worker.dispatchEvent(new Event('error')))
      return false
    }
  })
  const translator = new Translator()
  try {
    await assert.rejects(translator.translate('un', { from: 'fr', to: 'it' }), /worker/i)
    assert.equal(workers[0].terminated, true)
    assert.deepEqual(await translator.translate('deux', { from: 'fr', to: 'it' }), { text: 'deux' })
    assert.deepEqual(workers[1].calls, ['init', 'loadModel', 'loadModel', 'translate'])
  } finally {
    translator.dispose()
  }
})

test('no weights are fetched if the runtime has no Web Workers', async () => {
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: undefined })
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('weights'))
  const translator = new Translator()
  try {
    await assert.rejects(translator.translate('Hello'), /Web Workers/)
    assert.equal(fetch.mock.calls.length, 0)
  } finally {
    translator.dispose()
  }
})

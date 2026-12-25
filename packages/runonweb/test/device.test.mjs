import assert from 'node:assert/strict'
import { test, afterEach, mock, onTestFinished } from 'bun:test'
import { compactModelDevice, loadWithFallback, supportsShaderF16 } from '../src/core/device.ts'
import { visionOrEmbeddingDtype } from '../src/core/pipeline.ts'

afterEach(() => mock.restore())

function adapter(value) {
  const requestAdapter = mock(async () => value)
  const previous = Object.getOwnPropertyDescriptor(navigator, 'gpu')
  Object.defineProperty(navigator, 'gpu', { configurable: true, value: { requestAdapter } })
  onTestFinished(() => previous ? Object.defineProperty(navigator, 'gpu', previous) : delete navigator.gpu)
  return requestAdapter
}

test('compact models only load larger weights for an explicit WebGPU request', () => {
  assert.equal(compactModelDevice('auto'), 'wasm')
  assert.equal(compactModelDevice('wasm'), 'wasm')
  assert.equal(compactModelDevice('webgpu'), 'webgpu')
})

test('auto keeps adapters without shader-f16 on WebGPU and shares the probe', async () => {
  const probe = adapter({ features: new Set() })
  const load = () => loadWithFallback('auto', async (device) => [device, await visionOrEmbeddingDtype(device)])
  const [a, b] = await Promise.all([load(), load()])
  assert.deepEqual(a, ['webgpu', 'fp32'])
  assert.deepEqual(b, a)
  assert.equal(await supportsShaderF16(), false)
  assert.equal(probe.mock.calls.length, 1)
})

test('an absent GPU uses WASM once, explicit WASM skips the probe entirely', async () => {
  const probe = adapter(null)
  const { loadWithFallback } = await import('../src/core/device.ts?no-gpu')
  const start = mock(async (device) => device)
  assert.equal(await loadWithFallback('wasm', start), 'wasm')
  assert.equal(probe.mock.calls.length, 0)
  assert.equal(await loadWithFallback('auto', start), 'wasm')
  assert.equal(probe.mock.calls.length, 1)
  assert.equal(start.mock.calls.length, 2)
})

test('only an automatic GPU backend failure retries on WASM', async () => {
  adapter({ features: new Set(['shader-f16']) })
  const { loadWithFallback } = await import('../src/core/device.ts?backend-error')
  const attempts = []
  const start = async (device) => {
    attempts.push(device)
    if (device === 'webgpu') throw new Error('WebGPU shader compilation failed')
    return device
  }
  assert.equal(await loadWithFallback('auto', start), 'wasm')
  assert.deepEqual(attempts, ['webgpu', 'wasm'])
  await assert.rejects(loadWithFallback('webgpu', start), /shader compilation/)
  assert.deepEqual(attempts, ['webgpu', 'wasm', 'webgpu'])
  for (const error of [new TypeError('Failed to fetch'), new Error('HTTP 404'), new DOMException('WebGPU cancelled', 'AbortError')]) {
    const fail = mock(async () => { throw error })
    await assert.rejects(loadWithFallback('auto', fail), error)
    assert.equal(fail.mock.calls.length, 1)
  }
})

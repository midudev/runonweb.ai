import assert from 'node:assert/strict'
import { beforeEach, mock, test } from 'node:test'

const calls: Array<{ model: string; options: Record<string, unknown> }> = []
const env = { allowLocalModels: false, allowRemoteModels: true, localModelPath: '', backends: { onnx: { wasm: {} } } }
let failing = false

// A WebGPU adapter with shader-f16, so WebGPU is tried with q4f16, then q4.
Object.defineProperty(globalThis.navigator, 'gpu', {
  configurable: true,
  value: { requestAdapter: async () => ({ features: new Set(['shader-f16']) }) },
})

mock.module('@huggingface/transformers', {
  namedExports: {
    env,
    pipeline: async (_task: string, model: string, options: Record<string, unknown>) => {
      calls.push({ model, options })
      if (failing) throw new Error('Session could not be created')
      return async () => [{ generated_text: [] }]
    },
  },
})

const { TranscriptCleaner } = await import('./index.ts')

beforeEach(() => {
  calls.length = 0
  failing = false
})

test('keeps trying q4f16, then q4 on WebGPU', async () => {
  failing = true

  await assert.rejects(new TranscriptCleaner({ device: 'webgpu' }).load())

  assert.deepEqual(
    calls.map((call) => call.options.dtype),
    ['q4f16', 'q4']
  )
})

test('tries a chosen dtype once per device', async () => {
  failing = true

  await assert.rejects(new TranscriptCleaner({ device: 'webgpu', dtype: 'q4' }).load())

  assert.deepEqual(
    calls.map((call) => call.options.dtype),
    ['q4']
  )
})

test('loads the chosen dtype from the given model path', async () => {
  await new TranscriptCleaner({ device: 'wasm', dtype: 'q8', modelPath: '/models/' }).load()

  assert.equal(calls.length, 1)
  assert.equal(calls[0]?.model, 'onnx-community/s1-mini-ONNX')
  assert.equal(calls[0]?.options.dtype, 'q8')
  assert.equal(env.localModelPath, '/models/')
  assert.equal(env.allowRemoteModels, false)
})

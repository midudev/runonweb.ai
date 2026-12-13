import assert from 'node:assert/strict'
import { beforeEach, mock, test } from 'node:test'

const calls: Array<{ model: string; options: Record<string, unknown> }> = []
const env = { allowLocalModels: false, allowRemoteModels: true, localModelPath: '', backends: { onnx: { wasm: {} } } }

mock.module('@huggingface/transformers', {
  namedExports: {
    env,
    pipeline: async (_task: string, model: string, options: Record<string, unknown>) => {
      calls.push({ model, options })
      return async () => ({ text: '' })
    },
  },
})

const { SpeechToText } = await import('./index.ts')

beforeEach(() => {
  calls.length = 0
})

test('keeps the default quantization and the Hugging Face Hub', async () => {
  await new SpeechToText({ device: 'wasm' }).load()

  assert.equal(calls[0]?.model, 'onnx-community/whisper-tiny.en')
  assert.equal(calls[0]?.options.dtype, 'q8')
  assert.equal(env.allowRemoteModels, true)
})

test('loads the chosen quantization from the given model path', async () => {
  await new SpeechToText({
    model: 'onnx-community/whisper-base',
    modelPath: '/models/',
    device: 'wasm',
    dtype: (device) => (device === 'wasm' ? 'q4' : 'fp16'),
  }).load()

  assert.equal(calls[0]?.model, 'onnx-community/whisper-base')
  assert.equal(calls[0]?.options.dtype, 'q4')
  assert.equal(env.localModelPath, '/models/')
  assert.equal(env.allowRemoteModels, false)
})

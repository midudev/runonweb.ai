import assert from 'node:assert/strict'
import { mock, test } from 'node:test'

/** One ONNX Runtime build: its settings, and a session that loads anything. */
const ortBuild = () => ({
  env: { wasm: {} as { wasmPaths?: unknown } },
  Tensor: class {},
  InferenceSession: { create: async () => ({ release: async () => undefined }) },
})
const wasmBuild = ortBuild()
const webgpuBuild = ortBuild()

mock.module('onnxruntime-web/wasm', { namedExports: wasmBuild })
mock.module('onnxruntime-web/webgpu', { namedExports: webgpuBuild })
mock.module('@huggingface/transformers', {
  namedExports: { PreTrainedTokenizer: class {} },
})

// The smallest model the loader accepts: a one-number head and no cache layers.
const files: Record<string, BodyInit> = {
  'kev.json': JSON.stringify({
    name: 'kev-test',
    temperature: 1,
    hidden_size: 1,
    head_dim: 1,
    head_file: 'head.bin',
    onnx: { model: 'onnx/model.onnx', data: 'onnx/model.onnx.data' },
    cache: { layer_types: [] },
  }),
  'head.bin': new Float32Array(4),
  'tokenizer.json': '{}',
  'tokenizer_config.json': '{}',
  'onnx/model.onnx': new Uint8Array(1),
  'onnx/model.onnx.data': new Uint8Array(1),
}

globalThis.fetch = async (url) => {
  const file = String(url).split('/models/kev-test/')[1] ?? ''

  return file in files ? new Response(files[file]) : new Response(null, { status: 404 })
}

const { Classifier } = await import('./index.ts')

test("reads ONNX Runtime's files from the given paths", async () => {
  const classifier = new Classifier({
    model: 'kev-test',
    modelPath: 'http://localhost/models/',
    device: 'wasm',
    wasmPaths: (device) => ({ wasm: `/assets/ort-${device}.wasm`, mjs: `/assets/ort-${device}.mjs` }),
  })

  await classifier.load()

  assert.deepEqual(wasmBuild.env.wasm.wasmPaths, { wasm: '/assets/ort-wasm.wasm', mjs: '/assets/ort-wasm.mjs' })
  classifier.dispose()
})

test("keeps ONNX Runtime's own paths outside a page when none are given", async () => {
  const classifier = new Classifier({ model: 'kev-test', modelPath: 'http://localhost/models/', device: 'webgpu' })

  await classifier.load()

  assert.equal(webgpuBuild.env.wasm.wasmPaths, undefined)
  classifier.dispose()
})

import assert from 'node:assert/strict'
import { test, mock } from 'bun:test'

const wasm = {}
mock.module('onnxruntime-web/wasm', () => ({ env: { wasm } }))
let attempts = 0
mock.module('onnxruntime-web', () => ({
  env: {
    get wasm() {
      if (++attempts === 1) throw new Error('Runtime unavailable')
      return wasm
    },
  },
}))
const { loadOrtForDevice, loadOrt, ORT_WASM } = await import('../src/core/ort.ts')

test('a failed runtime setup allows a retry and still shares successful loads', async () => {
  const failed = loadOrtForDevice('wasm', () => {
    throw new Error('No path')
  })
  assert.equal(loadOrtForDevice('wasm'), failed)
  await assert.rejects(failed, /No path/)
  const retry = loadOrtForDevice('wasm', '/ort/')
  assert.equal(loadOrtForDevice('wasm'), retry)
  await retry
  assert.equal(wasm.wasmPaths, '/ort/')
  assert.equal(loadOrtForDevice('wasm', '/other/'), retry)
})

test('the default OCR runtime can be initialized again after failure', async () => {
  await assert.rejects(loadOrt(), /Runtime unavailable/)
  const retry = loadOrt()
  await retry
  assert.equal(wasm.wasmPaths, ORT_WASM)
  assert.equal(loadOrt(), retry)
})

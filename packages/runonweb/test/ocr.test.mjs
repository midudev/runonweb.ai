import assert from 'node:assert/strict'
import { test, mock, afterEach, onTestFinished, spyOn } from 'bun:test'

const recognize = mock(async () => [])
const destroy = mock(async () => {})
mock.module('onnxruntime-web', () => ({ env: { wasm: {} } }))
mock.module('paddleocr', () => ({
  PaddleOcrService: {
    createInstance: async () => ({
      recognize,
      destroy,
      processRecognition: () => ({ text: '', confidence: 1 }),
    }),
  },
}))
const { OCR } = await import('../src/ocr/index.ts')
afterEach(() => mock.restore())

function stubGlobal(name, value) {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, name)
  Object.defineProperty(globalThis, name, { configurable: true, value })
  onTestFinished(() =>
    descriptor ? Object.defineProperty(globalThis, name, descriptor) : delete globalThis[name],
  )
}

test('OCR accepts Blob and URL in a worker and closes its bitmap even if drawing fails', async () => {
  const close = mock()
  const bitmap = { width: 1, height: 1, close }
  const pixels = Uint8ClampedArray.of(10, 20, 30, 255)
  const drawImage = mock()
  stubGlobal('createImageBitmap', async (blob) => {
    assert.equal(await blob.text(), 'image')
    return bitmap
  })
  stubGlobal(
    'OffscreenCanvas',
    class {
      getContext() {
        return { drawImage, getImageData: () => ({ data: pixels }) }
      }
    },
  )
  spyOn(globalThis, 'fetch').mockImplementation(async (url) => {
    if (url.endsWith('inference.yml')) return new Response('character_dict:\n' + '- a\n'.repeat(100))
    if (url.endsWith('.onnx')) return new Response('weights')
    if (url === '/missing.png') return new Response(null, { status: 404 })
    return new Response('image')
  })
  const ocr = new OCR({ device: 'wasm' })
  try {
    await ocr.read(new Blob(['image']))
    await ocr.read('/doc.png')
    assert.equal(recognize.mock.calls.length, 2)
    assert.deepEqual(recognize.mock.calls[0][0], { width: 1, height: 1, data: Uint8Array.from(pixels) })
    assert.deepEqual(drawImage.mock.calls[1], [bitmap, 0, 0])
    drawImage.mockImplementationOnce(() => {
      throw new Error('Bad bitmap')
    })
    await assert.rejects(ocr.read('/doc.png'), /Bad bitmap/)
    assert.equal(close.mock.calls.length, 3)
    await assert.rejects(ocr.read('/missing.png'), /missing.png/)
  } finally {
    await ocr.dispose()
  }
  assert.equal(destroy.mock.calls.length, 1)
  await assert.rejects(ocr.load(), /disposed/)
})

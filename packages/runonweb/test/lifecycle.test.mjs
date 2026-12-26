import assert from 'node:assert/strict'
import { test, mock } from 'bun:test'

const pipeline = mock()
const pretrained = mock()
const processor = mock()
const image = mock()
mock.module('@huggingface/transformers', () => ({
  env: {},
  pipeline,
  AutoModelForImageTextToText: { from_pretrained: pretrained },
  AutoProcessor: { from_pretrained: processor },
  StyleTextToSpeech2Model: { from_pretrained: pretrained },
  AutoTokenizer: { from_pretrained: processor },
}))
mock.module('../src/image/engine.js', () => ({ BonsaiImagePipeline: { from_pretrained: image } }))
Object.defineProperty(globalThis.navigator, 'gpu', {
  configurable: true,
  value: { requestAdapter: async () => ({ features: new Set() }) },
})

const { TranscriptCleaner } = await import('../src/clean/index.ts')
const { DepthEstimator } = await import('../src/depth/index.ts')
const { ObjectDetector } = await import('../src/detect/index.ts')
const { TextEmbedder } = await import('../src/embed/index.ts')
const { Emojifier } = await import('../src/emoji/index.ts')
const { RemoveBackground } = await import('../src/remove-bg/index.ts')
const { SpeechToText } = await import('../src/stt/index.ts')
const { Translator } = await import('../src/translate/index.ts')
const { ImageCaptioner } = await import('../src/caption/index.ts')
const { ImageGenerator } = await import('../src/image/index.ts')
const { TextToSpeech } = await import('../src/tts/index.ts')

for (const Module of [
  TranscriptCleaner,
  DepthEstimator,
  ObjectDetector,
  TextEmbedder,
  Emojifier,
  RemoveBackground,
  SpeechToText,
  Translator,
  ImageCaptioner,
  ImageGenerator,
  TextToSpeech,
]) {
  test(`${Module.name}: disposing a pending load releases the old session without replacing a newer one`, async () => {
    const instance = new Module({ device: 'wasm', model: 'test/model' })
    const first = Promise.withResolvers()
    const started = Promise.withResolvers()
    const oldDispose = mock(async () => {})
    const newDispose = mock(async () => {})
    const start = mock(async () => {
      if (start.mock.calls.length === 1) {
        started.resolve()
        return first.promise
      }
      return { dispose: newDispose, destroy: newDispose }
    })
    pipeline.mockImplementation(start)
    image.mockImplementation(start)
    pretrained.mockImplementation(start)
    processor.mockImplementation(async () => ({}))

    const old = Promise.all([instance.load(), instance.load()])
    await started.promise
    instance.dispose()
    instance.dispose()
    const fresh = instance.load()
    first.resolve({ dispose: oldDispose, destroy: oldDispose })
    await Promise.all([old, fresh])
    await instance.load()
    assert.equal(start.mock.calls.length, 2)
    assert.equal(oldDispose.mock.calls.length, 1)
    assert.equal(newDispose.mock.calls.length, 0)
    assert.equal(instance.device, Module === ImageGenerator ? 'webgpu' : 'wasm')
    instance.dispose()
    instance.dispose()
    assert.equal(newDispose.mock.calls.length, 1)
    assert.equal(instance.device, null)
  })
}

test('a late model is released even when the instance is never used again', async () => {
  const dispose = mock(async () => {})
  const instance = new Emojifier({
    device: 'wasm',
    onProgress({ status }) {
      if (status === 'loading') instance.dispose()
    },
  })
  pipeline.mockImplementation(async () => ({ dispose }))
  await instance.load()
  assert.equal(instance.device, null)
  assert.equal(dispose.mock.calls.length, 1)
})

test('dispose waits for concurrent inferences using the same model, including failures', async () => {
  const first = Promise.withResolvers()
  const second = Promise.withResolvers()
  const bothRunning = Promise.withResolvers()
  const pending = [first, second]
  const pipe = async () => {
    const job = pending.shift()
    if (pending.length === 0) bothRunning.resolve()
    return job.promise
  }
  pipe.dispose = mock(async () => {})
  pipeline.mockImplementation(async () => pipe)
  const instance = new Emojifier({ device: 'wasm' })
  const a = instance.emojify('first')
  const b = instance.emojify('second')
  await bothRunning.promise
  instance.dispose()
  assert.equal(instance.device, null)
  assert.equal(pipe.dispose.mock.calls.length, 0)
  first.resolve([{ generated_text: '🍕' }])
  assert.equal((await a).text, '🍕')
  assert.equal(pipe.dispose.mock.calls.length, 0)
  second.reject(new Error('Failed to run'))
  await assert.rejects(b, /Failed to run/)
  assert.equal(pipe.dispose.mock.calls.length, 1)
})

test('inference still invokes an overridden public load method and can retry after failure', async () => {
  let loads = 0
  class Custom extends Emojifier {
    async load() {
      loads++
      await Promise.resolve()
      await super.load()
    }
  }
  const instance = new Custom({ device: 'wasm' })
  const pipe = async () => [{ generated_text: '☀️' }]
  pipeline.mockRejectedValueOnce(new Error('Interrupted')).mockResolvedValue(pipe)
  await assert.rejects(instance.emojify('sun'), /Interrupted/)
  assert.equal(instance.device, null)
  assert.equal((await instance.emojify('sun')).text, '☀️')
  assert.equal(loads, 2)
  instance.dispose()
})

for (const Module of [ImageCaptioner, ImageGenerator]) {
  test(`${Module.name}: the device is available to the ready callback`, async () => {
    const devices = []
    const instance = new Module({
      device: 'wasm',
      onProgress({ status }) {
        if (status === 'ready') devices.push(instance.device)
      },
    })
    pretrained.mockResolvedValue({})
    processor.mockResolvedValue({})
    image.mockResolvedValue({ destroy: async () => {} })
    await Promise.all([instance.load(), instance.load()])
    assert.deepEqual(devices, [instance.device])
    instance.dispose()
  })
}

for (const Module of [ImageCaptioner, TextToSpeech]) {
  test(`${Module.name}: an auxiliary file failure releases even a late model`, async () => {
    const model = Promise.withResolvers()
    const dispose = mock(async () => {})
    const instance = new Module({ device: 'wasm' })
    pretrained.mockImplementation(async () => model.promise)
    processor.mockRejectedValueOnce(new Error('Missing config'))
    await assert.rejects(instance.load(), /Missing config/)
    model.resolve({ dispose })
    await Bun.sleep(0)
    assert.equal(dispose.mock.calls.length, 1)
    assert.equal(instance.device, null)
    instance.dispose()
  })
}

test('errors from the ready callback release the pipeline before a retry', async () => {
  const dispose = mock(async () => {})
  pipeline.mockResolvedValue({ dispose })
  let first = true
  const instance = new Emojifier({
    device: 'wasm',
    onProgress({ status }) {
      if (status === 'ready' && first) {
        first = false
        throw new Error('Stopped')
      }
    },
  })
  await assert.rejects(instance.load(), /Stopped/)
  assert.equal(instance.device, null)
  assert.equal(dispose.mock.calls.length, 1)
  await instance.load()
  instance.dispose()
  assert.equal(dispose.mock.calls.length, 2)
})

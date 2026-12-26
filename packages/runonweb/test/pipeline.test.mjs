import assert from 'node:assert/strict'
import { mock, test } from 'bun:test'

const env = {}
const source = () => (env.allowLocalModels ? env.localModelPath : 'remote')
const pipeline = mock()
const pretrained = mock()
mock.module('@huggingface/transformers', () => ({
  env,
  pipeline,
  RawImage: { fromBlob: async (blob) => blob },
  AutoModelForImageTextToText: { from_pretrained: pretrained },
  AutoProcessor: { from_pretrained: pretrained },
  StyleTextToSpeech2Model: { from_pretrained: pretrained },
  AutoTokenizer: { from_pretrained: pretrained },
}))
const { imageToPipelineInput, loadPipeline } = await import('../src/core/pipeline.ts')
const { ImageCaptioner } = await import('../src/caption/index.ts')
const { loadKokoro } = await import('../src/tts/kokoro.ts')
const load = (model, modelPath) =>
  loadPipeline({ task: 'feature-extraction', device: 'wasm', model, modelPath })

test('Blob inputs work without browser DOM constructors', async () => {
  const blob = new Blob(['image'])
  assert.equal(await imageToPipelineInput(blob), blob)
})

test('loads share a source in parallel and isolate different sources, even on failure', async () => {
  const events = []
  const started = Promise.withResolvers()
  const finish = Promise.withResolvers()
  pipeline.mockImplementation(async (_task, model) => {
    events.push(['start', model, source()])
    if (model === 'a') await started.promise
    if (model === 'broken') {
      started.resolve()
      await finish.promise
    }
    events.push(['end', model, source()])
    if (model === 'a') finish.resolve()
    if (model === 'broken') throw new Error('Invalid model')
    return () => {}
  })
  const results = await Promise.allSettled([
    load('a', '/one/'),
    load('broken', '/one/'),
    load('b'),
    load('c', '/two/'),
  ])
  assert.deepEqual(
    results.map((r) => r.status),
    ['fulfilled', 'rejected', 'fulfilled', 'fulfilled'],
  )
  assert.deepEqual(events, [
    ['start', 'a', '/one/'],
    ['start', 'broken', '/one/'],
    ['end', 'a', '/one/'],
    ['end', 'broken', '/one/'],
    ['start', 'b', 'remote'],
    ['end', 'b', 'remote'],
    ['start', 'c', '/two/'],
    ['end', 'c', '/two/'],
  ])
})

test('caption and Kokoro loaders cannot switch an active local pipeline to remote weights', async () => {
  const started = Promise.withResolvers()
  const finish = Promise.withResolvers()
  pipeline.mockImplementation(async () => {
    started.resolve()
    await finish.promise
    assert.equal(source(), '/models/')
    return () => {}
  })
  const local = load('local', '/models/')
  await started.promise
  const sources = []
  pretrained.mockImplementation(async () => {
    sources.push(source())
    return {}
  })
  const caption = new ImageCaptioner({ device: 'wasm' }).load()
  const speech = loadKokoro({ device: 'wasm' })
  await Bun.sleep(0)
  finish.resolve()
  await Promise.all([local, caption, speech])
  assert.deepEqual(sources, ['remote', 'remote', 'remote', 'remote'])
})

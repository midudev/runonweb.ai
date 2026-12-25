import assert from 'node:assert/strict'
import { test, afterEach, mock, spyOn, onTestFinished } from 'bun:test'
import { TranscriptCleaner } from '../src/clean/index.ts'
import { TextEmbedder } from '../src/embed/index.ts'
import { Emojifier } from '../src/emoji/index.ts'
import { ImageGenerator, IMAGE_MODELS } from '../src/image/index.ts'
import { imageResources } from '../src/image/resources.ts'
import { SpeechToText } from '../src/stt/index.ts'
import { Translator } from '../src/translate/index.ts'
import { OCR } from '../src/ocr/index.ts'
import { SUPERTONIC_LANGUAGES, TTS_LANGUAGES, TextToSpeech } from '../src/tts/index.ts'
import { SUPERTONIC_MODEL, streamSupertonic } from '../src/tts/supertonic.ts'

afterEach(() => mock.restore())

test('OCR defaults to Tiny and keeps both larger models selectable', () => {
  assert.equal(new OCR().size, 'tiny')
  for (const size of ['small', 'medium']) assert.equal(new OCR({ size }).size, size)
})

test('Supertonic 3 shares 31 languages across voices and chunks Japanese safely', async () => {
  assert.equal(new TextToSpeech().voice, 'af_heart')
  assert.equal(new TextToSpeech({ size: 'tiny' }).voice, 'bella')
  const voice = new TextToSpeech({ size: 'multi' }).voice
  assert.equal(voice, 'st_f1')
  assert.equal(SUPERTONIC_LANGUAGES.length, 31)
  assert.deepEqual(SUPERTONIC_LANGUAGES, Object.keys(TTS_LANGUAGES))
  assert.equal(TTS_LANGUAGES.ja, 'Japanese')
  assert.equal(TTS_LANGUAGES.es, 'Spanish')
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => new Response(new Float32Array([1])))
  const inputs = []
  const pipe = async (input) => {
    inputs.push(input)
    return { audio: new Float32Array([0.5]) }
  }
  const sentence = 'あ'.repeat(119) + '𠮷' + 'い'.repeat(121)
  const chunks = await Array.fromAsync(streamSupertonic({ modelId: SUPERTONIC_MODEL, pipe }, sentence, voice, 1, 'ja'))
  assert.match(fetch.mock.calls[0][0], /open-world-group\/Supertonic-3-ONNX\/resolve\/main\/voices\/F1.bin$/)
  assert.deepEqual(chunks.map((c) => Array.from(c.text).length), [120, 120, 1])
  assert.equal(chunks.map((c) => c.text).join(''), sentence)
  assert.deepEqual(inputs, chunks.map((c) => `<ja>${c.text}</ja>`))
  assert.ok(chunks.every((c) => c.samplingRate === 44100))
})

test('invalid inputs never start a model load', async () => {
  const cases = [
    [new SpeechToText(), (m) => m.transcribe('clip.wav', { language: 'es' }), /multilingual/],
    [new Translator({ model: 'Xenova/opus-mt-en-es' }), (m) => m.translate('Hi', { to: 'fr' }), /only translates/],
    [new TranscriptCleaner(), (m) => m.clean(' '), /Text is empty/],
    [new TextEmbedder(), (m) => m.embed([]), /No text provided/],
    [new Emojifier(), (m) => m.emojify(''), /Text is empty/],
    [new TextToSpeech(), (m) => m.speak(' '), /Text is empty/],
    [new ImageGenerator(), (m) => m.generate(' '), /Prompt is empty/],
    [new ImageGenerator(), (m) => m.generate('cat', { width: 0 }), /width/],
    [new ImageGenerator(), (m) => m.generate('cat', { steps: 0 }), /steps/],
    [new ImageGenerator(), (m) => m.generate('cat', { signal: AbortSignal.abort() }), { name: 'AbortError' }],
  ]
  for (const [model, run, error] of cases) {
    const load = spyOn(model, 'load').mockImplementation(async () => {})
    await assert.rejects(run(model), error)
    assert.equal(load.mock.calls.length, 0)
  }
})

test('only the two matching Bonsai weights can use the sibling cache', async () => {
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => new Response())
  assert.deepEqual(imageResources('other/model'), {})
  for (const [model, other] of [Object.values(IMAGE_MODELS), Object.values(IMAGE_MODELS).reverse()]) {
    const { alternateWeightKeys, fetch: fetchWeight } = imageResources(model)
    const paths = ['text_encoder-mlx-4bit/model.safetensors', 'vae/diffusion_pytorch_model.safetensors']
    assert.deepEqual(Object.keys(alternateWeightKeys), paths)
    for (const path of paths) {
      assert.equal(alternateWeightKeys[path], `https://huggingface.co/${other}/resolve/main/${path}`)
      const init = { headers: { Range: 'bytes=0-63' } }
      await fetchWeight(`https://huggingface.co/${model}/resolve/main/${path}`, init)
      const [url, options] = fetch.mock.calls.at(-1)
      assert.ok(url.startsWith(`https://huggingface.co/${model}/resolve/`))
      assert.match(url, /\/resolve\/[a-f0-9]{40}\//)
      assert.ok(url.endsWith(path))
      assert.equal(options, init)
    }
  }
})

test('translator only loads the requested route and shares concurrent downloads', async () => {
  const workers = []
  class Worker extends EventTarget {
    constructor() {
      super()
      workers.push(this)
    }
    postMessage({ name, id, args }) {
      const result = name === 'translate' ? [args.route.join(',')] : true
      queueMicrotask(() => this.dispatchEvent(new MessageEvent('message', { data: { id, result } })))
    }
    terminate() {}
  }
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'Worker')
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: Worker })
  onTestFinished(() => previous ? Object.defineProperty(globalThis, 'Worker', previous) : delete globalThis.Worker)
  const fetch = spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('weights'))
  const translator = new Translator({ modelPath: 'https://models.example/' })
  onTestFinished(() => translator.dispose())
  const translate = (to) => translator.translate('Bonjour', { from: 'fr', to })
  const results = await Promise.all([translate('en'), translate('it')])
  assert.deepEqual(results, [{ text: 'fr-en' }, { text: 'fr-en,en-it' }])
  assert.equal(workers.length, 1)
  const urls = fetch.mock.calls.map((call) => call[0])
  assert.equal(new Set(urls).size, urls.length)
  assert.ok(urls.every((url) => /\/(fr-en|en-it)\//.test(url)))
  await translate('it')
  assert.equal(fetch.mock.calls.length, urls.length)
  await translator.load()
  assert.equal((await translator.translate('Hello')).text, 'en-es')
})

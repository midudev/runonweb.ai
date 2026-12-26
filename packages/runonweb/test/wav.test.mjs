import assert from 'node:assert/strict'
import { test } from 'bun:test'
import { TextToSpeech, float32ToWavBlob } from '../src/tts/index.ts'

const samples = Float32Array.of(-2, -1, -0.5, 0, 0.5, 1, 2)
for (const samplingRate of [24_000, 44_100]) {
  test(`speakToBlob encodes each chunk directly, with identical PCM and header at ${samplingRate} Hz`, async () => {
    class Streaming extends TextToSpeech {
      async *speakStream(text, options) {
        assert.equal(text, 'test')
        assert.equal(options.language, 'es')
        const audio = new Float32Array(4)
        audio.set(samples.subarray(0, 4))
        yield { audio, samplingRate, text }
        // A producer can reuse the same storage on the next iteration.
        audio.set(samples.subarray(4))
        yield { audio: audio.subarray(0, 3), samplingRate, text }
      }
    }
    const wav = await new Streaming().speakToBlob('test', { language: 'es' })
    assert.equal(wav.type, 'audio/wav')
    const buffer = await wav.arrayBuffer()
    assert.deepEqual(buffer, await float32ToWavBlob(samples, samplingRate).arrayBuffer())
    const view = new DataView(buffer)
    assert.equal(view.getUint32(4, true), buffer.byteLength - 8)
    assert.equal(view.getUint32(24, true), samplingRate)
    assert.equal(view.getUint32(40, true), samples.length * 2)
    assert.deepEqual(
      Array.from(samples, (_, i) => view.getInt16(44 + 2 * i, true)),
      [-32768, -32768, -16384, 0, 16383, 32767, 32767],
    )
  })
}

test('speakToBlob still honors a custom speak implementation', async () => {
  class Custom extends TextToSpeech {
    async speak() {
      return { audio: samples, samplingRate: 16_000 }
    }
  }
  const wav = await new Custom().speakToBlob('test')
  assert.deepEqual(await wav.arrayBuffer(), await float32ToWavBlob(samples, 16_000).arrayBuffer())
})

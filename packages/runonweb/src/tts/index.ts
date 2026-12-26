import { ModelResource } from '../core/model-resource.ts'
import type { Device, ProgressCallback, ProgressInfo, ResolvedDevice } from '../core/index.ts'
import { loadWithFallback } from '../core/device.ts'
import { DEFAULT_TTS_SIZE, type TTSSize } from './sizes.ts'
import { concatFloat32, float32ToWavBlob, streamToWavBlob } from './wav.ts'
import { defaultVoiceFor } from './voices.ts'
import type { SpeakChunk, TTSResult } from './types.ts'

export {
  DEFAULT_TTS_SIZE,
  TTS_SIZES,
  type TTSSize,
} from './sizes.ts'

export {
  DEFAULT_MULTI_VOICE,
  DEFAULT_TINY_VOICE,
  DEFAULT_VOICE,
  SUPERTONIC_LANGUAGES,
  TTS_LANGUAGES,
  TTS_VOICE_GROUPS,
  TTS_VOICES,
  defaultVoiceFor,
  getVoice,
  voiceGroupsFor,
  voiceLabel,
  voicesFor,
  type SupertonicLanguage,
  type TTSGender,
  type TTSLanguage,
  type TTSLocale,
  type TTSVoice,
} from './voices.ts'

export { float32ToWavBlob } from './wav.ts'
export type { SpeakChunk, TTSResult }

export type TTSOptions = {
  /** `tiny` = KittenTTS (~28 MB WASM by default). `small` = Kokoro 82M (default). `multi` = Supertonic 3 (31 languages). */
  size?: TTSSize
  /** Hugging Face model id. Kokoro / Supertonic only; ignored for `tiny`. */
  model?: string
  /** `auto` uses WASM for Kitten and prefers WebGPU for Kokoro and Supertonic. */
  device?: Device
  /** Voice id. Defaults to `af_heart` (small), `bella` (tiny) or `st_f1` (multi). See `TTS_VOICES`. */
  voice?: string
  /** Speaking speed. `1` is natural. */
  speed?: number
  /** Language for `multi` (see `TTS_LANGUAGES`). Kokoro / Kitten infer it from the voice. */
  language?: string
  /** Denoising steps for `multi`. Higher is slower and slightly cleaner. Default 5. */
  steps?: number
  onProgress?: ProgressCallback
}

export type SpeakOptions = {
  voice?: string
  speed?: number
  language?: string
  steps?: number
}

type SpeechEngine = {
  device: ResolvedDevice
  stream: (text: string, voice: string, speed: number, language: string, steps?: number) => AsyncGenerator<SpeakChunk>
  dispose: () => void | Promise<void>
}

/**
 * Text-to-speech that runs entirely in the browser.
 *
 * `small` (default) is Kokoro 82M: WebGPU, English / Spanish / French.
 * `tiny` is KittenTTS nano with 8 English voices (~28 MB WASM by default, ~60 MB with explicit WebGPU).
 * `multi` is Supertonic 3, 44.1 kHz, 31 languages, OpenRAIL-M.
 *
 * @example
 * ```ts
 * import { TextToSpeech } from 'runonweb/tts'
 *
 * const tts = new TextToSpeech({ voice: 'af_heart' })
 * await tts.load()
 * for await (const chunk of tts.speakStream('Hello from the browser')) {
 *   console.log(chunk.text, chunk.audio.length)
 * }
 * ```
 */
export class TextToSpeech {
  #size: TTSSize
  #model?: string
  #device: Device
  #voice: string
  #speed: number
  #language: string
  #steps?: number
  #onProgress?: ProgressCallback
  #runtime = new ModelResource(() => this.#loadInternal(), (engine) => engine.dispose())

  constructor(options: TTSOptions = {}) {
    this.#size = options.size ?? DEFAULT_TTS_SIZE
    this.#model = options.model
    this.#device = options.device ?? 'auto'
    this.#voice = options.voice ?? defaultVoiceFor(this.#size)
    this.#speed = options.speed ?? 1
    this.#language = options.language ?? 'en'
    this.#steps = options.steps
    this.#onProgress = options.onProgress
  }

  get size(): TTSSize {
    return this.#size
  }

  get device(): ResolvedDevice | null {
    return this.#runtime.current?.device ?? null
  }

  get voice(): string {
    return this.#voice
  }

  async load(): Promise<void> {
    return this.#runtime.load()
  }

  async #loadInternal(): Promise<SpeechEngine> {
    if (this.#size === 'tiny') {
      const mod = await import('./kitten.ts')
      const kitten = await mod.loadKitten(this.#device, this.#onProgress)
      return {
        device: kitten.device,
        stream: (text, voice, speed) => mod.streamKitten(kitten, text, voice, speed),
        dispose: () => mod.disposeKitten(kitten),
      }
    }
    if (this.#size === 'multi') {
      const mod = await import('./supertonic.ts')
      const st = await mod.loadSupertonic({
        model: this.#model,
        device: this.#device,
        onProgress: this.#onProgress,
      })
      return {
        device: st.device,
        stream: (text, voice, speed, language, steps) =>
          mod.streamSupertonic(st, text, voice, speed, language, steps),
        dispose: () => mod.disposeSupertonic(st),
      }
    }
    const mod = await import('./kokoro.ts')
    const kokoro = await loadWithFallback(this.#device, (device) =>
      mod.loadKokoro({ model: this.#model, device, onProgress: this.#onProgress })
    )
    return {
      device: kokoro.device,
      stream: (text, voice, speed) => mod.streamKokoro(kokoro, text, voice, speed),
      dispose: () => mod.disposeKokoro(kokoro),
    }
  }

  /** Yield PCM per sentence so the caller can play audio as it is generated. */
  async *speakStream(text: string, options: SpeakOptions = {}): AsyncGenerator<SpeakChunk> {
    if (!text.trim()) throw new Error('Text is empty')
    const { value: engine, release } = await this.#runtime.acquire(this.load())
    try {
      this.#onProgress?.({ status: 'synthesizing' })
      yield* engine.stream(
        text,
        options.voice ?? this.#voice,
        options.speed ?? this.#speed,
        options.language ?? this.#language,
        options.steps ?? this.#steps
      )
      this.#onProgress?.({ status: 'done' })
    } finally {
      release()
    }
  }

  /** Synthesize speech from text. Returns PCM samples + sample rate. */
  async speak(text: string, options: SpeakOptions = {}): Promise<TTSResult> {
    const chunks: Float32Array[] = []
    let samplingRate = 24_000
    for await (const chunk of this.speakStream(text, options)) {
      chunks.push(chunk.audio)
      samplingRate = chunk.samplingRate
    }
    return { audio: concatFloat32(chunks), samplingRate }
  }

  /** Synthesize and return a WAV Blob ready for playback / download. */
  async speakToBlob(text: string, options?: SpeakOptions): Promise<Blob> {
    // Subclasses may provide their own PCM synthesis via speak().
    if (this.speak !== TextToSpeech.prototype.speak) {
      const { audio, samplingRate } = await this.speak(text, options)
      return float32ToWavBlob(audio, samplingRate)
    }
    return streamToWavBlob(this.speakStream(text, options))
  }

  dispose(): void {
    this.#runtime.dispose()
  }
}

export async function speak(text: string, options?: TTSOptions & SpeakOptions): Promise<TTSResult> {
  const tts = new TextToSpeech(options)
  try {
    return await tts.speak(text, options)
  } finally {
    tts.dispose()
  }
}

export type { ProgressInfo, Device }

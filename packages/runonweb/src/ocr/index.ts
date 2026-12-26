import type { Device, ProgressCallback, ProgressInfo, ResolvedDevice } from '../core/index.ts'
import { OCR_CACHE_NAME } from '../core/cache.ts'
import { resolveDevice, takeOrtTurn } from '../core/device.ts'
import { createModelDownloader } from '../core/download.ts'
import { loadOrt, type OrtApi } from '../core/ort.ts'
import type { PaddleOcrService } from 'paddleocr'
import { DEFAULT_OCR_SIZE, type OCRSize } from './sizes.ts'

export { DEFAULT_OCR_SIZE, OCR_SIZES, type OCRSize } from './sizes.ts'

const HF = {
  tiny: {
    det: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx',
    rec: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx',
    yml: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.yml',
  },
  small: {
    det: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx',
    rec: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.onnx',
    yml: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.yml',
  },
  medium: {
    det: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/main/inference.onnx',
    rec: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.onnx',
    yml: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.yml',
  },
} as const

const PRESET = {
  tiny: 'PP-OCRv6_tiny',
  small: 'PP-OCRv6_small',
  medium: 'PP-OCRv6_medium',
} as const

export type OCROptions = {
  /** Model tier. Defaults to `tiny`. Use `small` or `medium` for Japanese. */
  size?: OCRSize
  /** Inference device. Defaults to `auto` (WebGPU when available, else WASM). */
  device?: Device
  onProgress?: ProgressCallback
}

export type OCRImageInput = Blob | File | string | HTMLImageElement | ImageData | HTMLCanvasElement

export type OCRBox = {
  xmin: number
  ymin: number
  xmax: number
  ymax: number
}

export type OCRLine = {
  text: string
  score: number
  box: OCRBox
}

export type OCRResult = {
  text: string
  lines: OCRLine[]
  confidence: number
}

/**
 * On-device OCR with PP-OCRv6 (PaddleOCR, Apache-2.0).
 *
 * @example
 * ```ts
 * import { OCR } from 'runonweb/ocr'
 *
 * const ocr = new OCR() // size: 'tiny'
 * await ocr.load()
 * const { text, lines } = await ocr.read(imageFile)
 * ```
 */
export class OCR {
  #size: OCRSize
  #device: Device
  #onProgress?: ProgressCallback
  #service: PaddleOcrService | null = null
  #loading: Promise<void> | null = null
  #pending: Promise<void> = Promise.resolve()
  #resolvedDevice: ResolvedDevice | null = null
  #disposed = false
  #disposeDone: Promise<void> | null = null

  constructor(options: OCROptions = {}) {
    this.#size = options.size ?? DEFAULT_OCR_SIZE
    this.#device = options.device ?? 'auto'
    this.#onProgress = options.onProgress
  }

  get size(): OCRSize {
    return this.#size
  }

  get device(): ResolvedDevice | null {
    return this.#resolvedDevice
  }

  async load(): Promise<void> {
    if (this.#disposed) throw new Error('OCR model was disposed')
    if (this.#service) return
    if (this.#loading) return this.#loading

    this.#loading = (async () => {
      const urls = HF[this.#size]
      this.#onProgress?.({ status: 'loading', progress: 0 })

      const download = createModelDownloader(OCR_CACHE_NAME, { onProgress: this.#onProgress, progress: 'total' })
      const [det, rec, yml, ort, preferred, { PaddleOcrService: PaddleOcrServiceCtor }] = await Promise.all([
        download(urls.det, 'det.onnx'),
        download(urls.rec, 'rec.onnx'),
        download(urls.yml),
        loadOrt(),
        resolveDevice(this.#device),
        import('paddleocr'),
      ])

      const charactersDictionary = parseCharacterDict(new TextDecoder().decode(yml))
      if (charactersDictionary[charactersDictionary.length - 1] !== ' ') {
        charactersDictionary.push(' ')
      }

      const service = await createService({
        ort,
        PaddleOcrServiceCtor,
        size: this.#size,
        det,
        rec,
        charactersDictionary,
        device: preferred,
      })

      // Paddle keeps its options after session creation. Release the raw weights
      // now that both sessions own their copies and no retry needs the originals.
      if (typeof structuredClone === 'function') {
        structuredClone(null, { transfer: [det, rec].filter((buffer) => buffer.byteLength) })
      }

      if (this.#disposed) {
        await takeOrtTurn(() => service.ocr.destroy())
        return
      }

      this.#service = service.ocr
      this.#resolvedDevice = service.device
      this.#onProgress?.({ status: 'ready', progress: 100 })
    })()

    try {
      await this.#loading
    } finally {
      this.#loading = null
    }
  }

  read(image: OCRImageInput): Promise<OCRResult> {
    if (this.#disposed) return Promise.reject(new Error('OCR model was disposed'))
    const job = this.#read(image)
    this.#pending = this.#pending.then(
      () => job.then(
        () => undefined,
        () => undefined,
      ),
    )
    return job
  }

  /**
   * Drop the sessions. Waits for an in-flight `read` so `destroy` cannot
   * release a session that is still inside OrtRun.
   */
  async dispose(): Promise<void> {
    if (this.#disposeDone) return this.#disposeDone
    this.#disposed = true
    this.#disposeDone = (async () => {
      await this.#pending
      await this.#loading
      const service = this.#service
      this.#service = null
      this.#resolvedDevice = null
      if (!service) return
      await takeOrtTurn(() => service.destroy())
    })()
    return this.#disposeDone
  }

  async #read(image: OCRImageInput): Promise<OCRResult> {
    if (this.#disposed) throw new Error('OCR model was disposed')
    await this.load()
    if (this.#disposed) throw new Error('OCR model was disposed')
    const service = this.#service
    if (!service) throw new Error('OCR model failed to load')

    this.#onProgress?.({ status: 'recognizing' })
    const pixels = await imageToPixels(image)
    const raw = await takeOrtTurn(() => {
      if (this.#disposed) throw new Error('OCR model was disposed')
      return service.recognize(pixels)
    })
    const processed = service.processRecognition(raw)

    const lines: OCRLine[] = raw.map((item) => ({
      text: item.text,
      score: item.confidence,
      box: {
        xmin: item.box.x,
        ymin: item.box.y,
        xmax: item.box.x + item.box.width,
        ymax: item.box.y + item.box.height,
      },
    }))

    this.#onProgress?.({ status: 'done' })
    return {
      text: processed.text,
      lines,
      confidence: processed.confidence,
    }
  }
}

export async function read(image: OCRImageInput, options?: OCROptions): Promise<OCRResult> {
  const ocr = new OCR(options)
  try {
    return await ocr.read(image)
  } finally {
    await ocr.dispose()
  }
}

export type { ProgressInfo, Device }

async function createService(opts: {
  ort: OrtApi
  PaddleOcrServiceCtor: typeof PaddleOcrService
  size: OCRSize
  det: ArrayBuffer
  rec: ArrayBuffer
  charactersDictionary: string[]
  device: ResolvedDevice
}): Promise<{ ocr: PaddleOcrService; device: ResolvedDevice }> {
  const tryDevice = async (device: ResolvedDevice) => {
    const providers = device === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm']
    const wrapped = {
      Tensor: opts.ort.Tensor,
      InferenceSession: {
        create: (modelBuffer: ArrayBuffer) =>
          opts.ort.InferenceSession.create(modelBuffer, { executionProviders: providers }),
      },
    }
    // Only the ORT proxy transfers ownership to a worker. Direct sessions copy
    // into the runtime, so the same buffers can also serve a WASM retry.
    const needsFallbackCopy = device === 'webgpu' && opts.ort.env.wasm.proxy
    return opts.PaddleOcrServiceCtor.createInstance({
      ort: wrapped as never,
      modelPreset: PRESET[opts.size],
      detection: { modelBuffer: needsFallbackCopy ? opts.det.slice(0) : opts.det },
      recognition: {
        modelBuffer: needsFallbackCopy ? opts.rec.slice(0) : opts.rec,
        charactersDictionary: opts.charactersDictionary,
      },
    })
  }

  try {
    return { ocr: await tryDevice(opts.device), device: opts.device }
  } catch (err) {
    if (opts.device === 'wasm') throw err
    return { ocr: await tryDevice('wasm'), device: 'wasm' }
  }
}

function parseCharacterDict(yml: string): string[] {
  const start = yml.indexOf('character_dict:')
  if (start < 0) throw new Error('PP-OCRv6 dictionary missing character_dict')
  const chars: string[] = []
  for (const rawLine of yml.slice(start).split('\n').slice(1)) {
    const item = rawLine.match(/^\s*-\s+(.*)$/)
    if (!item) {
      if (chars.length && /^\S/.test(rawLine)) break
      continue
    }
    chars.push(unquoteYaml(item[1] ?? ''))
  }
  if (chars.length < 100) throw new Error('PP-OCRv6 dictionary looks empty')
  return chars
}

function unquoteYaml(value: string): string {
  const v = value.trim()
  if (v === "''" || v === '""') return ''
  if ((v.startsWith("'") && v.endsWith("'")) || (v.startsWith('"') && v.endsWith('"'))) {
    const inner = v.slice(1, -1)
    if (v.startsWith("'")) return inner.replace(/''/g, "'")
    return inner.replace(/\\"/g, '"')
  }
  return v
}

async function imageToPixels(image: OCRImageInput): Promise<{ width: number; height: number; data: Uint8Array }> {
  if (typeof image === 'string') {
    if (typeof Image !== 'undefined') return drawPixels(await loadHtmlImage(image))
    const response = await fetch(image)
    if (!response.ok) throw new Error(`Could not load image: ${image} (${response.status})`)
    image = await response.blob()
  }
  // Workers have no DOM constructors. ImageData already exposes RGBA pixels.
  if ('data' in image) {
    return {
      width: image.width,
      height: image.height,
      data: new Uint8Array(image.data.buffer, image.data.byteOffset, image.data.byteLength),
    }
  }

  if ('width' in image) return drawPixels(image)
  const bitmap = await createImageBitmap(image)
  try {
    return drawPixels(bitmap)
  } finally {
    bitmap.close()
  }
}

function drawPixels(source: HTMLImageElement | HTMLCanvasElement | ImageBitmap) {
  const width = 'naturalWidth' in source ? source.naturalWidth || source.width : source.width
  const height = 'naturalHeight' in source ? source.naturalHeight || source.height : source.height
  const canvas = typeof document === 'undefined'
    ? new OffscreenCanvas(width, height)
    : document.createElement('canvas')
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('Could not get 2d context')
  ctx.drawImage(source, 0, 0)
  const { data } = ctx.getImageData(0, 0, width, height)
  return {
    width,
    height,
    data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
  }
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error(`Could not load image: ${src}`))
    img.src = src
  })
}

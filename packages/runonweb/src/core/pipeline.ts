import {
  toProgressInfo,
  type Device,
  type ProgressCallback,
  type ResolvedDevice,
} from './index.ts'
import { isBackendError, loadWithFallback, supportsShaderF16 } from './device.ts'
import { notifyReady } from './model-resource.ts'
import { withModelSource } from './model-source.ts'

export type DTypeName = 'auto' | 'fp32' | 'fp16' | 'q8' | 'int8' | 'uint8' | 'q4' | 'bnb4' | 'q4f16'
export type DType = DTypeName | Record<string, DTypeName>

export type PipelineLoadOptions = {
  task: string
  model: string
  /** Defaults to `auto` (WebGPU when available, else WASM). */
  device?: Device
  /** Quantization. A function receives the resolved device so modules can pick per backend. */
  dtype?: DType | ((device: ResolvedDevice) => DType | Promise<DType>)
  /**
   * Base URL for self-hosted weights (e.g. `/models/`). When set, `model` is resolved as
   * `<modelPath>/<model>/…` instead of the Hugging Face Hub.
   */
  modelPath?: string
  /** Try full precision on the GPU before allowing a WASM fallback. */
  retryFp32?: boolean
  onProgress?: ProgressCallback
  pipelineOptions?: Record<string, unknown>
}

export type LoadedPipeline = {
  pipe: CallableFunction & { dispose?: () => Promise<void> }
  device: 'webgpu' | 'wasm'
}

/**
 * Shared loader for Transformers.js pipelines with device resolution + progress.
 */
export async function loadPipeline(options: PipelineLoadOptions): Promise<LoadedPipeline> {
  options.onProgress?.({ status: 'loading', progress: 0 })

  const transformers = import('@huggingface/transformers')
  return loadWithFallback(options.device ?? 'auto', async (device) => {
    const { pipeline, env } = await transformers

    const dtype = typeof options.dtype === 'function'
      ? await options.dtype(device)
      : (options.dtype ?? (device === 'webgpu' ? 'fp32' : 'q8'))

    // The threaded WASM build crashes with "memory access out of bounds" when the
    // page is not cross-origin isolated (no SharedArrayBuffer). It happens at the
    // end of the first download and a reload works. One thread avoids the spawn.
    const wasm = env.backends?.onnx?.wasm
    if (wasm && !globalThis.crossOriginIsolated) wasm.numThreads = 1

    const isNode =
      typeof process !== 'undefined' &&
      Boolean((process as { versions?: { node?: string } }).versions?.node) &&
      typeof window === 'undefined' &&
      !('WorkerGlobalScope' in globalThis)

    const create = (precision: DType) => withModelSource(env, options.modelPath, () =>
      pipeline(options.task as never, options.model, {
        device: (isNode && device === 'wasm' ? 'cpu' : device) as never,
        dtype: precision,
        progress_callback: (data: Record<string, unknown>) => {
          options.onProgress?.(toProgressInfo(data))
        },
        ...options.pipelineOptions,
      })
    )

    let pipe: LoadedPipeline['pipe']
    try {
      pipe = await create(dtype)
    } catch (error) {
      // Only retry models known to have an fp32 export. BEN2 ships fp16 only.
      if (device !== 'webgpu' || !options.retryFp32 || dtype === 'fp32' || !isBackendError(error)) throw error
      pipe = await create('fp32')
    }

    notifyReady(options.onProgress, () => pipe.dispose?.())
    return { pipe, device }
  })
}

/** Models with fp16 and fp32 exports can stay on WebGPU without shader-f16. */
export async function visionOrEmbeddingDtype(device: ResolvedDevice): Promise<DTypeName> {
  if (device === 'wasm') return 'q8'
  return (await supportsShaderF16()) ? 'fp16' : 'fp32'
}

export async function imageToPipelineInput(
  image: Blob | File | string | HTMLImageElement | HTMLCanvasElement | ImageData
): Promise<string | import('@huggingface/transformers').RawImage> {
  if (typeof image === 'string') return image

  const { RawImage } = await import('@huggingface/transformers')

  if (typeof HTMLImageElement !== 'undefined' && image instanceof HTMLImageElement) {
    if (!image.complete || image.naturalWidth === 0) {
      if (image.src && !image.src.startsWith('blob:')) return image.src
    }
    const canvas = document.createElement('canvas')
    canvas.width = image.naturalWidth || image.width
    canvas.height = image.naturalHeight || image.height
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Could not get 2d context')
    ctx.drawImage(image, 0, 0)
    return RawImage.fromCanvas(canvas)
  }

  if (typeof HTMLCanvasElement !== 'undefined' && image instanceof HTMLCanvasElement) {
    return RawImage.fromCanvas(image)
  }

  if (typeof ImageData !== 'undefined' && image instanceof ImageData) {
    return new RawImage(image.data, image.width, image.height, 4)
  }

  return RawImage.fromBlob(image as Blob)
}

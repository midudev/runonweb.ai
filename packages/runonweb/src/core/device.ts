export type Device = 'webgpu' | 'wasm' | 'auto'
export type ResolvedDevice = 'webgpu' | 'wasm'

type GpuProbeResult = {
  available: boolean
  shaderF16: boolean
}

let gpuProbePromise: Promise<GpuProbeResult> | null = null

function probeWebGPU(): Promise<GpuProbeResult> {
  if (gpuProbePromise) return gpuProbePromise

  gpuProbePromise = (async (): Promise<GpuProbeResult> => {
    try {
      const gpu = (globalThis as { navigator?: { gpu?: GPU } }).navigator?.gpu
      if (!gpu) return { available: false, shaderF16: false }
      const adapter = await gpu.requestAdapter()
      if (!adapter) return { available: false, shaderF16: false }
      return {
        available: true,
        shaderF16: Boolean(adapter.features?.has('shader-f16')),
      }
    } catch {
      return { available: false, shaderF16: false }
    }
  })()

  return gpuProbePromise
}

/**
 * Detect whether WebGPU is available in this environment.
 * Result (including the in-flight probe) is cached after the first check.
 */
export async function isWebGPUAvailable(): Promise<boolean> {
  return (await probeWebGPU()).available
}

/**
 * Detect whether the WebGPU adapter supports `shader-f16`.
 * Reuses the cached WebGPU adapter probe.
 */
export async function supportsShaderF16(): Promise<boolean> {
  return (await probeWebGPU()).shaderF16
}

/**
 * Resolve `auto` to `webgpu` when available, otherwise `wasm`.
 */
export async function resolveDevice(device: Device = 'auto'): Promise<ResolvedDevice> {
  if (device === 'webgpu' || device === 'wasm') return device
  return (await isWebGPUAvailable()) ? 'webgpu' : 'wasm'
}

/**
 * RF-DETR Nano and Kitten have much smaller CPU weights. Decide before
 * probing the GPU so automatic loads never request their fp32 exports.
 */
export function compactModelDevice(requested: Device): ResolvedDevice {
  return requested === 'webgpu' ? 'webgpu' : 'wasm'
}

// A failed download, user cancellation or invalid model is not a GPU failure.
// Retrying those on a second backend can download hundreds of MB unnecessarily.
export function isBackendError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)
  if (error instanceof Error && error.name === 'AbortError') return false
  if (/failed to fetch|networkerror|invalid model|file not found|unauthorized|forbidden|HTTP [45]\d\d/i.test(message)) {
    return false
  }
  return /webgpu|gpu(adapter|device|buffer)|shader|execution provider|no available backend|(?:create|initialize) (?:a )?session|session initialization|out of memory|failed to call OrtRun|^\d+$/i.test(message)
}

/** Auto may retry one failed WebGPU initialization. Respect explicitly selected backends. */
export async function loadWithFallback<T>(
  requested: Device,
  start: (device: ResolvedDevice) => Promise<T>
): Promise<T> {
  const device = await resolveDevice(requested)
  try {
    return await start(device)
  } catch (error) {
    if (requested !== 'auto' || device !== 'webgpu' || !isBackendError(error)) throw error
    return start('wasm')
  }
}

/**
 * Global queue for direct ONNX Runtime Web (WebGPU/WASM) session runs.
 * ONNX Runtime Web's WebGPU backend uses a single global execution context
 * and throws "Session already started" if two `session.run()` calls overlap.
 */
let ortQueue: Promise<unknown> = Promise.resolve()

export function takeOrtTurn<T>(fn: () => Promise<T>): Promise<T> {
  const next = ortQueue.then(fn, fn)
  ortQueue = next.then(
    () => undefined,
    () => undefined
  )
  return next
}

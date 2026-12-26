import type { ResolvedDevice } from './device.ts'

export const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/'

export type OrtApi = typeof import('onnxruntime-web')
/** Where ONNX Runtime reads its `.wasm` and `.mjs` files: a URL prefix or the files themselves. */
export type OrtWasmPaths = import('onnxruntime-web').Env.WasmPrefixOrFilePaths
let ortPromise: Promise<OrtApi> | undefined

/** PaddleOCR uses the default JSEP build. */
export function loadOrt(): Promise<OrtApi> {
  if (ortPromise) return ortPromise
  ortPromise = import('onnxruntime-web').then((ort) => {
    ort.env.wasm.wasmPaths = ORT_WASM
    ort.env.wasm.numThreads = 1
    return ort
  })
  void ortPromise.catch(() => {
    ortPromise = undefined
  })
  return ortPromise
}

const ortModules = new Map<ResolvedDevice, Promise<OrtApi>>()

/**
 * One ONNX Runtime Web build per backend. `onnxruntime-web/webgpu` is the native WebGPU EP: it runs 8-bit
 * MatMulNBits, which the JSEP build in the default entry rejects, but its CPU side lacks GatherBlockQuantized
 * (the int4 embeddings). `onnxruntime-web/wasm` has every CPU kernel the model needs.
 *
 * ONNX Runtime keeps one `env` per build, so the first caller that loads a build sets its `wasmPaths`.
 */
export function loadOrtForDevice(
  ep: ResolvedDevice,
  wasmPaths?: OrtWasmPaths | ((device: ResolvedDevice) => OrtWasmPaths)
): Promise<OrtApi> {
  let mod = ortModules.get(ep)
  if (!mod) {
    mod = (ep === 'webgpu' ? import('onnxruntime-web/webgpu') : import('onnxruntime-web/wasm')).then((ort) => {
      if (wasmPaths) ort.env.wasm.wasmPaths = typeof wasmPaths === 'function' ? wasmPaths(ep) : wasmPaths
      else if (typeof window !== 'undefined' || 'WorkerGlobalScope' in globalThis) ort.env.wasm.wasmPaths = ORT_WASM
      if (!globalThis.crossOriginIsolated) ort.env.wasm.numThreads = 1
      return ort as OrtApi
    })
    ortModules.set(ep, mod)
    void mod.catch(() => ortModules.delete(ep))
  }
  return mod
}

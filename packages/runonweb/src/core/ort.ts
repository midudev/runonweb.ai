import type { ResolvedDevice } from './device.ts'

export const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/'

export type OrtApi = typeof import('onnxruntime-web')
let ortPromise: Promise<OrtApi> | undefined

/** PaddleOCR uses the default JSEP build. */
export function loadOrt(): Promise<OrtApi> {
  ortPromise ??= import('onnxruntime-web').then((ort) => {
    ort.env.wasm.wasmPaths = ORT_WASM
    ort.env.wasm.numThreads = 1
    return ort
  })
  return ortPromise
}

const ortModules = new Map<ResolvedDevice, Promise<OrtApi>>()

/**
 * One ONNX Runtime Web build per backend. `onnxruntime-web/webgpu` is the native WebGPU EP: it runs 8-bit
 * MatMulNBits, which the JSEP build in the default entry rejects, but its CPU side lacks GatherBlockQuantized
 * (the int4 embeddings). `onnxruntime-web/wasm` has every CPU kernel the model needs.
 */
export function loadOrtForDevice(ep: ResolvedDevice): Promise<OrtApi> {
  let mod = ortModules.get(ep)
  if (!mod) {
    mod = (ep === 'webgpu' ? import('onnxruntime-web/webgpu') : import('onnxruntime-web/wasm')).then((ort) => {
      if (typeof window !== 'undefined' || 'WorkerGlobalScope' in globalThis) ort.env.wasm.wasmPaths = ORT_WASM
      if (!globalThis.crossOriginIsolated) ort.env.wasm.numThreads = 1
      return ort as OrtApi
    })
    ortModules.set(ep, mod)
  }
  return mod
}

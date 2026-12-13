export const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/'

export type OrtApi = typeof import('onnxruntime-web')
let ortPromise: Promise<OrtApi> | undefined

/** OCR and Kitten share the default build. Classify needs a separate build per device. */
export function loadOrt(): Promise<OrtApi> {
  ortPromise ??= import('onnxruntime-web').then((ort) => {
    ort.env.wasm.wasmPaths = ORT_WASM
    ort.env.wasm.numThreads = 1
    return ort
  })
  return ortPromise
}

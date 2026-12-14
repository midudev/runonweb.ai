import { IMAGE_MODELS } from './sizes.ts'

// These snapshots have byte-identical encoder and VAE weights. Check the LFS
// hashes again before updating either revision. The denoisers are different.
export const IMAGE_REVISIONS = {
  [IMAGE_MODELS.binary]: 'd1b3ac11a7f1ba61d84b277339daeeed4a98e0e2',
  [IMAGE_MODELS.ternary]: '2c24c81b934a658ba5590cf39088ba929985b4a8',
}

export const SHARED_IMAGE_WEIGHTS = [
  'text_encoder-mlx-4bit/model.safetensors',
  'vae/diffusion_pytorch_model.safetensors',
]

export function imageResources(model: string) {
  if (model !== IMAGE_MODELS.binary && model !== IMAGE_MODELS.ternary) return {}
  const other = model === IMAGE_MODELS.binary ? IMAGE_MODELS.ternary : IMAGE_MODELS.binary
  const root = `https://huggingface.co/${model}/resolve/`
  const current = root + 'main/'
  const pinned = root + IMAGE_REVISIONS[model] + '/'
  const alternate = `https://huggingface.co/${other}/resolve/main/`
  return {
    // Preserve existing URL keys, including offline caches populated before pinning.
    alternateWeightKeys: Object.fromEntries(SHARED_IMAGE_WEIGHTS.map((path) => [path, alternate + path])),
    fetch: (input: RequestInfo | URL, init?: RequestInit) => {
      if (typeof input === 'string' && input.startsWith(current)) {
        input = pinned + input.slice(current.length)
      }
      return fetch(input, init)
    },
  }
}

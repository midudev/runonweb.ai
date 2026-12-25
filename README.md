# runonweb.ai

Free, open-source AI modules that run in the browser. Live demos + the `runonweb` package.

- One import per task: `runonweb/stt`, `runonweb/remove-bg`, `runonweb/embed`…
- WebGPU when available, with smaller WASM defaults for RF-DETR Nano and Kitten. Nothing leaves the device.
- Every module is built on an open model. Each demo page credits the base model, author and license. The code is MIT; the models keep their own licenses (see [License](#license)).

```bash
pnpm install
pnpm dev        # astro dev --background is preferred, see AGENTS.md
pnpm check      # astro check (types)
pnpm build
```

Monorepo: the site lives in [`packages/web`](./packages/web) (Astro + Cloudflare Workers) and the library in [`packages/runonweb`](./packages/runonweb). Root scripts forward to `web`. Every push to `main` is built and deployed by Cloudflare Workers Builds on the `runonweb` Worker (root directory `/packages/web`, `pnpm install --frozen-lockfile && pnpm run build`, then `pnpm exec cf deploy dist` with build variables `PNPM_VERSION=11.28.0` and `SKIP_DEPENDENCY_INSTALL=1`).

## Package

```ts
import { SpeechToText } from 'runonweb/stt'
import { RemoveBackground } from 'runonweb/remove-bg'
import { ImageCaptioner } from 'runonweb/caption'
import { DepthEstimator } from 'runonweb/depth'
import { ObjectDetector } from 'runonweb/detect'
import { TextEmbedder, cosineSimilarity } from 'runonweb/embed'
import { Classifier } from 'runonweb/classify'
import { Translator, LANGS } from 'runonweb/translate'
import { Emojifier } from 'runonweb/emoji'
import { TextToSpeech } from 'runonweb/tts'
import { isWebGPUAvailable } from 'runonweb/core'
```

Source and API docs: [`packages/runonweb`](./packages/runonweb).

## Modules

| Module | Base model | License | Download (WebGPU / WASM) |
|--------|-----------|---------|--------------------------|
| `runonweb/stt` | Whisper tiny.en (OpenAI) | Apache-2.0 | ~154 MB / ~44 MB · multilingual demo ~95 MB / ~44 MB |
| `runonweb/remove-bg` | BEN2 | MIT | ~219 MB on both |
| `runonweb/caption` | LFM2.5-VL-450M (Liquid AI) · 9 languages | LFM Open License v1.0 (free < USD 10M revenue) | ~548 MB / ~508 MB |
| `runonweb/depth` | Depth Anything V2 Small | Apache-2.0 | ~50 MB / ~27 MB |
| `runonweb/detect` | RF-DETR Nano (Roboflow) | Apache-2.0 | ~108 MB (opt-in) / ~29 MB (default) |
| `runonweb/ocr` | PP-OCRv6 tiny (default) / small / medium (PaddlePaddle) | Apache-2.0 | ~6 MB / ~31 MB / ~139 MB (same files on both) |
| `runonweb/embed` | all-MiniLM-L6-v2 (sentence-transformers) | Apache-2.0 | ~45 MB / ~23 MB |
| `runonweb/classify` | Kev-0.8B (Jared Palmer) on Qwen3.5-0.8B-Base, LoRA merged + ONNX by runonweb (`training/kev-onnx`) | Apache-2.0 | ~750 MB · `large` (Kev-4B) ~2.7 GB (same files on both) |
| `runonweb/translate` | Firefox Translations (Mozilla, Marian NMT via Bergamot WASM) · optional M2M100 418M (Meta) | MPL-2.0 · MIT (M2M100) | Bergamot ~21–55 MB per pair on WASM · M2M100 ~640 MB on both |
| `runonweb/clean` | S1-mini (Superwhisper) | Apache-2.0 + naming term | ~365 MB / ~413 MB |
| `runonweb/emoji` | text2emoji-tiny (trained by runonweb, `training/text2emoji`) | MIT | ~4 MB on both |
| `runonweb/tts` | Kokoro 82M (hexgrad) / Supertonic 3 (Supertone) / KittenTTS nano | Apache-2.0 · OpenRAIL-M (Supertonic) | ~326 MB (WebGPU) or ~93 MB (WASM) / ~200 MB (FP16), ~398 MB (FP32) or ~207 MB (WASM) / ~60 MB (opt-in WebGPU) or ~28 MB (default WASM) |
| `runonweb/image` | Bonsai Image 4B binary / ternary (Prism ML, on FLUX.2 Klein) | Apache-2.0 | WebGPU only · ~2.85 GB / ~3.28 GB |

See the [model review](./MODEL_REVIEW.md) for measurements and alternatives. Sizes are approximate. The catalog (names, colors, base model, license) lives in [`packages/web/src/data/models.ts`](./packages/web/src/data/models.ts).

### Choosing a backend

- Prefer WebGPU except for RF-DETR Nano and Kitten, which default to the smaller WASM downloads. Pass `device: 'webgpu'` to opt in to their fast fp32 models. With `device: 'auto'`, use WASM when WebGPU is unavailable, the model needs a WASM runtime, or a GPU session fails. Respect explicit WASM requests. Check the resolved `device` after loading.
- Validate the outputs on real inputs as well as startup. RF-DETR and Kitten work in fp32 on WebGPU. RF-DETR fp16 returned identical scores across different photos. Kitten int8 on GPU generated distorted or invalid audio.
- On compatible GPUs, multilingual Whisper Tiny uses an fp32 encoder and fp16 decoder. Keep both graphs in fp32 for Tiny.en. MiniLM and Depth Anything use fp32 on adapters without shader-f16.
- Emoji, OPUS-MT and M2M100 work in q8 on WebGPU with Transformers.js 4.3.1. Short inputs may be faster in WASM. The default Firefox Translations models require Bergamot WASM for their 106 language pairs and HTML support.
- BEN2 works on WebGPU with the workspace pin to ONNX Runtime Web 1.29.0. The SDK falls back to WASM on shader failures. ORMBG also runs with this pin and is faster, with less reliable edges on complex scenes.
- The default `onnxruntime-web` entry is the JSEP build: its `MatMulNBits` only runs 2/4-bit weights, so 8-bit layers fail at session creation (`nbits_ == 4 || nbits_ == 2 was false`). `onnxruntime-web/webgpu` (the native WebGPU EP, also what Transformers.js uses) runs them, but its CPU side has no `GatherBlockQuantized` (int4 embeddings), so the WASM fallback must load `onnxruntime-web/wasm`. `runonweb/classify` picks the entry per backend.

## Adding a module

1. Create `packages/runonweb/src/<name>/index.ts` using `loadPipeline` from `core/pipeline.ts`. Pick an explicit `dtype` per device and comment the resulting download size.
2. Add the export to `packages/runonweb/package.json`.
3. Add a `Model` entry to `packages/web/src/data/models.ts` with name, color, base model, author, license and size.
4. Add `packages/web/src/pages/models/<slug>.astro` + `packages/web/src/scripts/models/<slug>.ts`. Reuse `ModelShell`, `DemoStatus`, `DemoButton`, `ImageDropzone` and `createDemoUI`.
6. Test the model in the browser on both backends before shipping; see the backend notes above.
5. Only use models whose license allows redistribution and commercial use (Apache-2.0, MIT, BSD, CC-BY). Avoid `-NC` licenses.

## License

The code in this repository and the `runonweb` package is [MIT](./LICENSE).

The MIT license does not cover the models. The package ships no weights: the browser downloads them from the Hugging Face Hub on first use, and each model keeps the license its authors chose. The [Modules](#modules) table lists them per module, and [`MODELS.md`](./MODELS.md#licenses) per variant, with links to the three that add terms of their own:

- `runonweb/caption`: LFM Open License v1.0, free for individuals and companies under USD 10M annual revenue.
- `runonweb/tts` with `size: 'multi'`: OpenRAIL-M, with use restrictions (no impersonation, deception or illegal use).
- `runonweb/clean`: Apache-2.0, plus the duty to keep calling the model "S1-mini" by "Superwhisper".

The fonts in [`packages/web/src/assets/fonts`](./packages/web/src/assets/fonts) are Geist, under the SIL Open Font License 1.1 ([LICENSE](./packages/web/src/assets/fonts/LICENSE)).

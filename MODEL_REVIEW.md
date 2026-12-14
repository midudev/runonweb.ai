# Browser model review · 2026-12-14

**PP-OCRv6 Tiny** is now the OCR default. **Supertonic 3** replaces version 2 for multilingual speech and starts selected on the site. The SDK keeps Kokoro for existing voice IDs and its Apache-2.0 default. Keep **BEN2** for edge quality. **SD-Turbo** is a promising fast option for image generation.

[Image comparison](./docs/bonsai-vs-sd-turbo.jpg) · [Spanish voices](./docs/voices-es.mp3) · [English voices](./docs/voices-en.mp3)

[Download inventory](./MODELS.md) · [SDK examples](./packages/runonweb/README.md) · [Loading regression tests](./packages/runonweb/test/loading.test.mjs)

## Measurements

Local Chromium 156 on Apple silicon, WebGPU with `shader-f16` and single-threaded WASM. Transformers.js 4.3.1 uses ONNX Runtime Web 1.29.0 in this workspace. The direct ONNX loaders use 1.30.0. Tests used the [demo samples](./packages/web/public/samples) and the [catalog prompts](./packages/web/src/data/models.ts). Times below are wall-clock observations on one machine. Model sizes use decimal units and exclude runtime files.

| Module | Loading and inference | Alternative and decision |
| --- | --- | --- |
| Speech recognition | English Tiny.en now transcribes without invalid task or language tokens. Verified partial text, segment times and plain output on JFK with both backends. Multilingual Tiny now keeps the encoder in fp32 and runs the decoder in fp16 with shader-f16. The English-only model keeps both graphs in fp32. Both use q8 on WASM. | [Whisper Base](https://huggingface.co/onnx-community/whisper-base/tree/main/onnx) recovered the opening of the Spanish passage more accurately and still made mistakes. Over five clips, median WASM time rose from 1.24 to 2.55 s. Base uses about 77 MB of q8 weights alone versus 41 MB for Tiny. Offer Base for difficult clips. |
| Background removal | [BEN2 weights](https://huggingface.co/PramaLLC/BEN2/commit/cefc11af9e32f2d98a6abbc9eafc2a90dba1289b) appeared on 28 January 2025, after [ORMBG](https://huggingface.co/schirrmacher/ormbg/commit/c26d0499dcc7ab261e71deaa0713f42d6dcdd5b5) on 27 May 2024. BEN2 fp16 takes 219 MB. The loader now avoids a second WASM attempt when the first one was already on WASM. On four images the median warm WebGPU pass took 613 ms. | [ORMBG](https://huggingface.co/onnx-community/ormbg-ONNX/tree/main/onnx) fp16 took 150 ms with 88 MB. Both cut out the dog and portraits. ORMBG left part of a remote and background around the cats. Prefer BEN2 for edge quality. ORMBG q8 on WASM took about 6.4 s per image in a separate pipeline test. |
| Captions | Keep LFM2.5-VL-450M with image splitting disabled and the short 48-token prompt. The no-f16 GPU path costs 909 MB versus 508 MB on WASM. Keep the full-precision vision encoder on GPUs without shader-f16. The French portrait caption invented a beard. | [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/main/onnx) needs about 321 MB of weights with the same fp16 and q4f16 mix. It requires reversed processor arguments and answered in English even for the Spanish and French prompts in this test. Avoid a direct swap. |
| Depth | V2 Small fp16 produced a non-flat map in 63 ms on the second street image and 43 ms on the second portrait. WASM q8 needs 27 MB. Reuse the estimator between images. | [V3 Small](https://huggingface.co/onnx-community/depth-anything-v3-small/tree/main) ships about 105 MB in fp32. Loading that export with the installed depth pipeline failed at inference with a missing callable processor. It needs a separate integration before quality can be compared. |
| Object detection | RF-DETR Nano defaults to q8 on WASM (28.8 MB). Explicit WebGPU uses fp32 (108.1 MB). Warm median 683 ms on WASM vs 28 ms on WebGPU across nine images at threshold 0.5. | [RF-DETR Small](https://huggingface.co/onnx-community/rfdetr_small-ONNX/tree/main/onnx) takes only 2.3 MB more than Nano on WASM but ran in 1,230 ms there. It returned 13 boxes on the street versus 10, including more traffic lights. Extra boxes need labeled evaluation before treating them as improvements. |
| OCR | Tiny saves 24.9 MB per fresh download (6.3 vs 31.2 MB). Direct ONNX sessions now reuse the original buffers for fallback and release them after initialization. This avoids cloning the detector and recognizer, about 6 MB for Tiny. The proxy path keeps its retry copies. | [PP-OCRv6 Tiny](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html) supports 49 languages including Spanish and French. The Spanish menu took 157 ms with Tiny versus 248 ms with Small on a repeat GPU pass. Both read accented words. Use Small or Medium for Japanese. Medium took 754 ms on the same menu in a separate pass. |
| Classification | Kev now requests only the prefix cache for the state and hidden states for each question. On the catalog's three-question example the total returned tensor payload fell from 83.69 to 20.74 MB. WebGPU and WASM returned identical probabilities before and after. | [Kev-0.6B](https://huggingface.co/onnx-community/kev-0.6b-ONNX) has about 339 MB of q4f16 weights, a different packed input format and [lower transfer accuracy](https://huggingface.co/jaredpalmer/kev-0.6b). Keep 0.8B. Use the existing 4B option for accuracy-sensitive work after evaluating on target data. |
| Embeddings | Keep MiniLM with mean pooling and normalized batches. The same candidate won on WebGPU and WASM for all three queries. Warm batches of six took about 4 and 31 ms respectively. Skip empty batches before loading. | [BGE Small EN v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) with CLS pooling took about 6 and 60 ms. WASM matched the three winners. WebGPU fp16 ranked a tire repair first for the recipe query. Never mix embeddings from different models in an index. |
| Translation | Firefox Translations now loads only the requested route. A fresh translator called with French to English fetched three files for that pair, avoiding the default English to Spanish pair (36.6 MB). Verified HTML preservation on French to Spanish via English and subsequent default translation. | The default [Bergamot](https://github.com/mozilla/translations) engine requires WASM. Explicit OPUS-MT and M2M100 models now select WebGPU first. [M2M100](https://huggingface.co/Xenova/m2m100_418M) is useful for missing language routes or many directions. Its 640 MB roughly equals 17 typical 37 MB direct models. A pivot can reuse a previously loaded leg. |
| Transcript cleanup | Keep [S1-mini by Superwhisper](https://huggingface.co/superwhisper/s1-mini) with q4f16 on capable GPUs and q4 fallback. The correction sample resolved Friday to Thursday. Empty input now fails before a 365–413 MB download. | [Punctuation Restoration Small](https://huggingface.co/paincupid/punctuation-restoration-small) covers more languages for punctuation alone. It does not resolve spoken corrections or perform the full formatting task. |
| Emoji | Keep the local 4.4 MB q8 T5 in the demo. Production preview returned 🍕❤️ for the pizza sample, omitting the dog. The first run also fetched the shared ONNX runtime. Select WebGPU first and skip loading on empty input. | [EmojiLM](https://huggingface.co/KomeijiForce/t5-base-emojilm/tree/main) provides a roughly 898 MB PyTorch checkpoint. A browser export, quantization and sequence-quality evaluation would be needed. No evidence that it justifies replacing the tiny model. |
| Speech synthesis | The demo uses Supertonic 3. Keep Kokoro for existing SDK voices and Kitten for small English downloads. All three produced finite, non-silent PCM. Kokoro now reuses a compiled eSpeak module for Spanish and French. Six sentences made one WASM request instead of six, with matching phonemes. Warm median phonemization fell from 79 to 17 ms. | [Supertonic 3](https://huggingface.co/supertone-oss-archive/supertonic-3) expands from 5 to 31 languages. The [community export](https://huggingface.co/open-world-group/Supertonic-3-ONNX) runs in Transformers.js. Its three graphs and one voice take 200.4 MB with shader-f16, 398.4 MB on other GPUs and 207.4 MB on WASM with only the denoiser quantized. |
| Image generation | Keep Bonsai binary by default. Both variants now share the encoder and VAE in IndexedDB. Invalid or already cancelled requests skip model loading. See the transfer measurements below. | Ternary remains the higher-budget option. [SD-Turbo Web](https://huggingface.co/gizza-ai/sd-turbo-web) offers a smaller mixed-precision alternative, about 1.74 GB with its nof16q8 files. It uses another runtime pipeline and license. See the matched examples below. |

## WebGPU follow-up

RF-DETR Nano and Kitten use their smaller WASM weights by default, saving 79.3 MB and 32.4 MB respectively. Pass `device: 'webgpu'` to load the larger weights for repeated inference. The other GPU-capable models continue to prefer WebGPU in automatic mode, including emoji and OPUS-MT, whose q8 weights are identical across backends. The shared loader only retries a backend initialization failure. It propagates cancelled requests and network failures. Depth Anything, MiniLM, Supertonic 3 and multilingual Whisper Tiny can also use fp32 on GPUs without shader-f16. The [download inventory](./MODELS.md) lists the additional cost. Passing `device: 'wasm'` still works. ONNX Runtime can use CPU kernels for individual unsupported operations in a WebGPU session.

| Model | WebGPU | WASM | Model download (GPU / CPU) |
| --- | ---: | ---: | ---: |
| RF-DETR Nano | 28 ms | 683 ms | 108.1 / 28.8 MB |
| KittenTTS Nano | 138 ms | 2,400 ms | 60.0 / 27.6 MB |
| Text2emoji Tiny | 47 ms | 4 ms | 4.4 MB on both |
| OPUS-MT en → es | 134 ms | 41 ms | same q8 weights |

Warm medians exclude model loading. The same browser ran the same SDK inputs once on each backend. These samples are too small to estimate typical latency across hardware. The comparison covers inference and SDK input processing, with files already in memory.

- **Detection.** Warm up on cats, then run corgi, street, man-car, football, pizzas, airport, savanna, portrait and cats. Eight of nine pictures had identical lists of labels after sorting. The airport photo had one airplane above threshold on GPU versus two on CPU. The [fp16 and q4f16 exports](https://huggingface.co/onnx-community/rfdetr_nano-ONNX/tree/main/onnx) returned the same low scores across different images. The 25 MB q4 model missed the portrait and airport aircraft. The live camera now skips busy frames and reuses the canvas. A synthetic 5 fps stream delivered 25 frames and 25 detection updates over five seconds. Stopping released the track.
- **Speech synthesis.** The opt-in GPU path uses the [fp32 Kitten graph](https://huggingface.co/KittenML/kitten-tts-nano-0.8-fp32) with native WebGPU. The two exports have identical voice archives, so both reuse the existing cache. The int8 graph on GPU produced distorted audio in the native build and non-finite samples in JSEP. The comparison uses the English train sentence below three times after warmup. A separate short-input test used “Hello world.”, “See you tomorrow.” and “Hello from the browser.” three times each after a warmup. The median across nine calls was 66 ms for WebGPU and 890 ms for WASM. Loading and playback are excluded.
- **Text.** Warm up on “I love pizza and my dog”. For emoji, run “Happy birthday”, “I love cats”, “It is raining” and the warmup again. OPUS-MT used “Hello world” and “I will be here tomorrow.” Both models returned the same strings across backends. M2M100 q8 also matched across English, Spanish and French. The faster q4f16 variant generated repeated tokens. The default Firefox Translations demo still needs its WASM runtime for the pair weights and HTML support.
- **Whisper.** Test the 11 demo clips with segment timestamps and explicit languages. Warm up on JFK and repeat JFK last. The fp32 encoder with fp16 decoder took a median 287 ms versus 303 ms for full fp32 and reduced download from 154.2 to 95.3 MB. Six transcripts were identical, two differed in punctuation or hyphenation, three showed word or character changes. There was no reference accuracy evaluation. Reducing the encoder precision caused long repetitions in Spanish and Japanese. The English-only Tiny.en fp16 decoder failed graph validation, so it remains fp32.
- **Fallback.** Repeated detection, emoji and Kitten in an isolated tab with `navigator.gpu` unavailable. All three resolved to WASM and returned usable outputs. [Offline tests](./packages/runonweb/test/device.test.mjs) cover missing adapters, missing shader-f16, backend errors, network errors and cancellation.

## Trying alternatives without changing defaults

Use these independently. Each instance loads its own model on first use. Call `dispose()` when finished.

```ts
import { RemoveBackground } from 'runonweb/remove-bg'
import { OCR } from 'runonweb/ocr'
import { SpeechToText } from 'runonweb/stt'
import { ObjectDetector } from 'runonweb/detect'

const quickCutout = new RemoveBackground({ model: 'onnx-community/ormbg-ONNX' })
const japaneseReader = new OCR({ size: 'small' })
const spanish = new SpeechToText({ model: 'onnx-community/whisper-base', language: 'es' })
const moreBoxes = new ObjectDetector({ model: 'onnx-community/rfdetr_small-ONNX' })
```

## Reproducing the comparisons

- Start the site from `packages/web` with `pnpm exec astro dev --background` in a fresh browser profile. Use the same backend, inputs and model instance for repeated calls. Run `node --test packages/runonweb/test/*.test.mjs` at the repository root for offline regressions. Use `pnpm models:sizes` to refresh file listings and check that shared image weights still have matching LFS hashes.
- For cutouts, run the Transformers.js background-removal pipeline on afro, portrait, corgi and cats, then repeat. Time the pipeline through the raw result, excluding PNG encoding. Composite the two sets over the same contrasting color to check edges. For detection, use the SDK with cats, corgi, street and man-car, twice. Report the second pass median. For embeddings, batch each demo query with its five candidates, repeat four times and discard the first round.
- For speech, use JFK, Spanish ES, Spanish LATAM, Japanese and Libri Brief in that order with explicit languages and segment timestamps. For eSpeak alternate “Hola desde el navegador.” and “Bonjour depuis le navigateur.” three times. Count resource requests, which can include HTTP cache hits. The timing covers phonemization only.
- For Kev-0.8B, alternate all ONNX outputs with the selected outputs in the same session. Sum float32 tensor element counts × 4 across the four runs per request. Warm WebGPU medians were about 101 and 99 ms. WASM varied around 3 s. The payload reduction measures returned tensors only. Peak memory, power and sustained throughput were not measured.

## Speech synthesis comparison

| Engine | WebGPU | WASM | Download, GPU / CPU |
| --- | ---: | ---: | --- |
| Supertonic 3, F1 | 79 ms | 2,821 ms | 200.4 / 207.4 MB |
| Supertonic 2, F1 | 101 ms | untested | ~263 MB |
| Kokoro, Heart / Dora | 384 ms | 6,874 ms | 326.1 / 92.9 MB |
| Kitten, Bella (English only) | 138 ms | 2,400 ms | 60.0 / 27.6 MB |

Warm median per sentence after discarding one pass per language. Three alternating English and Spanish rounds at speed 1, five denoising steps for Supertonic. Kitten was remeasured on both backends with the updated SDK after a separate “Hello world.” warmup. Its linked English sample comes from the earlier WASM run. Timed text to PCM, excluding loading and playback. Supertonic 3 used the Transformers.js pipeline directly with F1 preloaded. Other engines ran through the SDK. Output duration varied from 4.1 to 7.5 seconds. These are local timings for the following two sentences.

- [Spanish audio](./docs/voices-es.mp3) plays Supertonic 3, Kokoro, then Supertonic 2. “El tren sale a las tres de la tarde y llega a Madrid antes de la cena.”
- [English audio](./docs/voices-en.mp3) plays Supertonic 3, Kokoro, then Kitten. “The train leaves at three in the afternoon and arrives in London before dinner.”

Supertonic 3 sounded smoother than version 2 around “llega a Madrid”. Whisper Base dropped the “a” before Madrid in one GPU clip. Kokoro sounded more expressive in English. These are listening observations from one voice per language and engine. The [OpenRAIL-M terms](https://huggingface.co/supertone-oss-archive/supertonic-3/blob/main/LICENSE) apply to Supertonic. The integrated SDK also synthesized Italian on WASM and the production preview generated 44.1 kHz WAVs in Japanese and Spanish.

## Bonsai and SD-Turbo on WebGPU

![Four models generating a bonsai, a cat, a rainy street and an alpine lake](./docs/bonsai-vs-sd-turbo.jpg)

| Variant | Fresh download | Steps | First image after loading | Warm median |
| --- | ---: | ---: | ---: | ---: |
| SD-Turbo nof16q8 | 1.74 GB | 1 | 1,474 ms | 997 ms |
| SD-Turbo fp16 | 2.52 GB | 1 | 998 ms | 604 ms |
| Bonsai Binary | 2.85 GB | 4 | 6,068 ms | 2,513 ms |
| Bonsai Ternary | 3.28 GB | 4 | 3,549 ms | 3,290 ms |

Used the four catalog prompts in the order shown, 512 × 512 and seed 123. The generators use different noise algorithms. Median covers the last three prompts. The Bonsai SDK includes PNG encoding. The [SD-Turbo Web trial](https://huggingface.co/gizza-ai/sd-turbo-web/tree/d2df2e40f2251622ec60053b0e9bfa8c64b7f14d) used ORT WebGPU, a 77-token CLIP input and a single Euler step at timestep 999, timed to canvas. Downloads exclude model runtimes. Session setup times depended on caches and test order.

SD-Turbo fp16 was 4.2× faster than Binary here. The smaller nof16q8 variant saved 39% in model downloads and works without shader-f16. Both produced a clearer cat face and stronger reflections on wet asphalt. Bonsai showed the ceramic studio more clearly. One seed per scene is too little to rank general quality. Keep Bonsai available for its existing controls and Apache-2.0 weights. Consider an opt-in fast preset for 512 × 512 after checking [SD-Turbo's terms](https://huggingface.co/gizza-ai/sd-turbo-web) and testing other GPUs. Powered by Stability AI.

## Image transfer accounting

The [binary](https://huggingface.co/prism-ml/bonsai-image-binary-4B-mlx-1bit/tree/d1b3ac11a7f1ba61d84b277339daeeed4a98e0e2) and [ternary](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit/tree/2c24c81b934a658ba5590cf39088ba929985b4a8) snapshots have identical encoder and VAE file hashes. The engine requests selected ranges. Full repository files overstate the browser download.

| GET response bodies | Binary first | Ternary after binary |
| --- | ---: | ---: |
| Text encoder | 1,775,012,864 B | 0 B |
| VAE | 99,503,174 B | 0 B |
| Denoiser | 965,426,176 B | 1,398,946,816 B |
| Total including tokenizer and configs, rounded | 2.85 GB | 1.41 GB |

Used a bonsai in a ceramic pot, 256 × 256, four steps, seed 123. Sum GET content lengths by safetensors path, including header probes. Dispose before switching variants. Estimated cold ternary size is 3.28 GB by adding back the common ranges. After a reload, both generated visible PNGs with all Prism ML fetches blocked. Existing duplicate copies are left intact. Cache eviction or a missing chunk can cause another range request.

These checks cover representative samples. They do not establish benchmark accuracy, speech naturalness, or behavior on mobile and other GPU drivers. Alternatives without local timings were evaluated from published files and model cards.

# runonweb

Run AI locally in the browser with one import. No API keys, backend, or file uploads.

## Install

```bash
npm install runonweb
```

## Quick start

```ts
import { removeBackground } from 'runonweb/remove-bg'

const png = await removeBackground(imageFile)
const url = URL.createObjectURL(png)
```

`imageFile` can be a `File` from an `<input type="file">`. The first call downloads the model; the browser caches it for later use.

For repeated operations, reuse an instance and call `dispose()` when finished:

```ts
import { RemoveBackground } from 'runonweb/remove-bg'

const remover = new RemoveBackground({
  onProgress: ({ status, progress }) => console.log(status, progress),
})

const first = await remover.remove(firstFile)
const second = await remover.remove(secondFile)

remover.dispose()
```

Concurrent calls to `load()` on one instance share initialization. For OCR, classification, KittenTTS and Firefox Translations, separate instances can also share downloads of the same files. Each instance owns its inference session.

Call `dispose()` when you finish with an instance. You can also call it while a model is loading. It won't cancel a shared download. For OCR, use `await ocr.dispose()` and create a new instance for the next document.

## Backend selection

The SDK prefers WebGPU when the model supports it. RF-DETR Nano and Kitten default to smaller WASM downloads, even on WebGPU devices. For repeated use, opt in with `device: 'webgpu'`. With `device: 'auto'`, WASM can take over if the adapter is missing or GPU initialization fails. Check `instance.device` after loading. The runtime can still require WASM files for a WebGPU session. Image generation requires WebGPU.

## More examples

### Speech to text

```ts
import { transcribe } from 'runonweb/stt'

const { text } = await transcribe(audioFile, {
  onPartial: (partial) => console.log(partial),
})
```

### Image captioning

```ts
import { caption } from 'runonweb/caption'

const { text } = await caption(imageFile, {
  language: 'es',
  detail: 'short', // 'short' | 'detailed' | 'more'
})
```

> **License:** Image captioning uses the LFM Open License v1.0. It is free for individuals and companies under USD 10M annual revenue; larger companies need a [commercial license](https://huggingface.co/LiquidAI/LFM2.5-VL-450M/blob/main/LICENSE).

### Depth estimation

```ts
import { estimateDepth } from 'runonweb/depth'

const { depth } = await estimateDepth(imageFile)
const url = URL.createObjectURL(depth) // Grayscale PNG: brighter means closer.
```

### Object detection

```ts
import { detect } from 'runonweb/detect'

// WASM by default (~29 MB). Add device: 'webgpu' for faster repeated detection (~108 MB).
const objects = await detect(imageFile, { threshold: 0.5 })
// [{ label: 'cat', score: 0.98, box: { xmin, ymin, xmax, ymax } }]
```

### OCR

```ts
import { read } from 'runonweb/ocr'

const { text, lines } = await read(imageFile, {
  size: 'tiny', // default · use 'small' or 'medium' for Japanese
})
```

Inside a Web Worker, pass `ImageData` directly or use a `Blob`, `File` or image URL in browsers with `createImageBitmap` and `OffscreenCanvas`.

### Text embeddings

```ts
import { embed, cosineSimilarity } from 'runonweb/embed'

const { embeddings } = await embed(['Hello world', 'Hola mundo'])
const similarity = cosineSimilarity(embeddings[0], embeddings[1])
```

### Text classification

```ts
import { classify } from 'runonweb/classify'

const { answers } = await classify({
  state: 'Shoes arrived two weeks late and in the wrong size.',
  questions: {
    department: {
      type: 'choice',
      instructions: 'Which team should handle this?',
      criteria: { returns: null, shipping: null, billing: null },
    },
    escalate: {
      type: 'noul',
      instructions: 'Does this need urgent human attention?',
    },
  },
})

console.log(answers.department.choice)
console.log(answers.escalate.noul) // Probability of "yes".
```

### Translation

```ts
import { translate } from 'runonweb/translate'

const { text } = await translate('Hello world', {
  from: 'en',
  to: 'es',
})
```

The default Firefox Translations pair models use Bergamot and require WASM. For WebGPU translation, pass `model: 'Xenova/m2m100_418M'` (~640 MB) or a pair-specific model such as `model: 'Xenova/opus-mt-en-es'`. Use Firefox Translations when you need HTML preservation.

### Transcript cleanup

```ts
import { clean } from 'runonweb/clean'

const { text } = await clean(
  'so um i need to like send the report by uh friday',
  { styling: 'semi-formal', structure: 'prose', context: 'general' },
)
```

### Text to emoji

```ts
import { emojify } from 'runonweb/emoji'

const { text, emojis } = await emojify('I love pizza and my dog')
// text: '🍕❤️🐶'
```

### Text to speech

```ts
import { TextToSpeech } from 'runonweb/tts'

const tts = new TextToSpeech({ size: 'multi', voice: 'st_f1' })
const wav = await tts.speakToBlob('Hello from the browser')
const url = URL.createObjectURL(wav)

tts.dispose()
```

Use `speakToBlob()` for a WAV download. It encodes each sentence as it arrives, so long recordings use less memory. Use `speak()` for Float32 samples or `speakStream()` for playback while synthesis continues.

Supertonic 3 (`multi`) supports 31 languages at 44.1 kHz. Set `language` on the instance or per call, for example `tts.speakToBlob('Hola mundo', { language: 'es' })` before disposal. The [ONNX export](https://huggingface.co/open-world-group/Supertonic-3-ONNX) uses FP16 on compatible GPUs (~200 MB), FP32 on other GPUs (~398 MB) and a quantized denoiser on WASM (~207 MB).

The SDK still defaults to Kokoro (`small`, voice `af_heart`). Choose `tiny` for KittenTTS in English (~28 MB on WASM by default, ~60 MB with explicit WebGPU).

### Text to image

Requires WebGPU.

```ts
import { generateImage } from 'runonweb/image'

const { image } = await generateImage('A bonsai tree in a ceramic studio')
const url = URL.createObjectURL(image) // PNG Blob.
```

## License

The runonweb code is MIT. The MIT license does not cover the models: the package ships no weights, the browser downloads them from the Hugging Face Hub on first use, and each model keeps the license its authors chose. Check it before you ship.

| Module | Model | License |
| --- | --- | --- |
| `stt` | Whisper tiny.en (OpenAI) | Apache-2.0 |
| `remove-bg` | BEN2 (Prama LLC) | MIT |
| `caption` | LFM2.5-VL-450M (Liquid AI) | [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-VL-450M/blob/main/LICENSE): free under USD 10M annual revenue |
| `depth` | Depth Anything V2 Small | Apache-2.0 |
| `detect` | RF-DETR Nano (Roboflow) | Apache-2.0 |
| `ocr` | PP-OCRv6 (PaddlePaddle) | Apache-2.0 |
| `embed` | all-MiniLM-L6-v2 (sentence-transformers) | Apache-2.0 |
| `classify` | Kev-0.8B / Kev-4B (Jared Palmer, on Qwen3.5) | Apache-2.0 |
| `translate` | Firefox Translations (Mozilla) · M2M100 418M (Meta) | MPL-2.0 · MIT |
| `clean` | S1-mini (Superwhisper) | [Apache-2.0 + naming term](https://huggingface.co/superwhisper/s1-mini/blob/main/LICENSE): keep calling it "S1-mini" by "Superwhisper" |
| `emoji` | text2emoji-tiny (runonweb) | MIT |
| `tts` | Kokoro 82M (hexgrad) · Supertonic 3 (Supertone) · KittenTTS nano | Apache-2.0 · [OpenRAIL-M](https://huggingface.co/supertone-oss-archive/supertonic-3/blob/main/LICENSE) (`size: 'multi'`, use restrictions) · Apache-2.0 |
| `image` | Bonsai Image 4B (Prism ML, on FLUX.2 Klein) | Apache-2.0 |

[API documentation and live demos](https://runonweb.ai/docs) · [Model details and licenses](https://runonweb.ai/models)

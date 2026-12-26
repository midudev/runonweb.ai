/** Per-page SEO: titles, descriptions and JSON-LD built from the model catalog. */
import { models, modelGroups, modelsByInput, shortSize, translationCoverage, type Model } from '../data/models'
import { SITE, absoluteUrl } from '../data/site'

/**
 * Hand-written search copy per model. Titles lead with what people type
 * ("speech-to-text in the browser", "remove background") and stay ≤52 chars so
 * " · runonweb" still fits in a result; descriptions stay ≤155 chars.
 */
const MODEL_SEO: Record<string, { title: string; description: string }> = {
  ocr: {
    title: 'Free image to text converter with local OCR',
    description:
      'Extract text from photos, receipts and documents in your browser with PP-OCRv6. Up to 50 languages, three sizes, free, and no image is ever uploaded.',
  },
  'remove-bg': {
    title: 'Free background remover for transparent PNGs',
    description:
      'Remove the background from any photo in your browser and download a transparent PNG. BEN2 runs locally: free, unlimited, no upload.',
  },
  stt: {
    title: 'Free speech-to-text with Whisper in your browser',
    description:
      'Transcribe a recording or audio file with Whisper in your browser. Get text and timestamps using WebGPU or WebAssembly. Free, with no audio uploads.',
  },
  caption: {
    title: 'AI image caption and alt text generator',
    description:
      'Generate image captions and alt text in 9 languages in your browser with LFM2.5-VL. Use WebGPU or WASM with no image uploads.',
  },
  depth: {
    title: 'Depth map generator with Depth Anything V2',
    description:
      'Turn any photo into a depth map in your browser with Depth Anything V2. Free, runs on WebGPU or WASM, and the image never leaves your device.',
  },
  detect: {
    title: 'Object detection in the browser with RF-DETR',
    description:
      'Detect and label 80 kinds of objects with bounding boxes in your browser. RF-DETR Nano with a 29 MB WASM download and optional WebGPU acceleration.',
  },
  embed: {
    title: 'Text embeddings with MiniLM in the browser',
    description:
      'Generate 384-dimensional text embeddings with MiniLM. Compare sentences by cosine similarity and build semantic search in JavaScript with WebGPU or WASM.',
  },
  classify: {
    title: 'Zero-shot text classification in the browser',
    description:
      'Classify text in your browser: yes/no, multiple-choice and rating questions answered with calibrated probabilities. Free, private, on-device.',
  },
  translate: {
    title: 'Free browser translator with Firefox Translations',
    description:
      `Translate text in your browser after the first model download. Try English, Spanish, French and more, or use ${translationCoverage.direct} direct routes in JavaScript.`,
  },
  clean: {
    title: 'Free transcript cleaner for English dictation',
    description:
      'Clean speech-to-text transcripts in your browser: drop filler words, fix self-corrections, format numbers and punctuate. Free and local.',
  },
  emoji: {
    title: 'Text to emoji converter with on-device AI',
    description:
      'Turn any English sentence into emojis in your browser with a 4 MB text-to-emoji model. Instant, free, and nothing leaves the tab.',
  },
  image: {
    title: 'Text-to-image generator with FLUX.2 Klein',
    description:
      'Generate images from text prompts in your browser with Bonsai Image 4B (FLUX.2 Klein) on WebGPU. No API key, no upload, free.',
  },
  tts: {
    title: 'Free text-to-speech in 31 languages',
    description:
      'Turn text into speech and download a WAV file locally. Try Supertonic 3, Kokoro or KittenTTS with voices in English, Spanish, French and more.',
  },
}

type Question = { q: string; a: string }

const taskQuestions: Record<string, Question> = {
  ocr: {
    q: 'Which OCR size should I use for a receipt?',
    a: 'Start with Tiny, the 6 MB default for 49 languages. For Japanese, use small or medium. Check the confidence scores and compare unclear lines with the original photo.',
  },
  'remove-bg': {
    q: 'Does the transparent PNG keep the original dimensions?',
    a: 'Yes. The output has the same width and height as the source photo. The alpha channel stores transparency, including partially transparent edges around hair and fur.',
  },
  stt: {
    q: 'Can Whisper generate timestamps for subtitles?',
    a: 'Pass `timestamps: "segment"` to get phrase start and end times in seconds. Word mode divides each phrase into words and estimates their timing within the phrase.',
  },
  caption: {
    q: 'How do I turn a caption into accessible alt text?',
    a: 'Start with the short caption. Verify the details against the image and edit the text to explain its purpose on the page. A purely decorative image can use an empty alt attribute.',
  },
  depth: {
    q: 'How do I read a grayscale depth map?',
    a: 'Lighter pixels indicate closer surfaces and darker pixels indicate more distant surfaces. The map shows relative depth within the photo. Use it as a mask for blur or parallax effects.',
  },
  detect: {
    q: 'How can I reduce false detections?',
    a: 'Raise the confidence threshold and check a representative set of images. Lower it if the detector misses objects. The returned boxes use pixel coordinates from the original image.',
  },
  embed: {
    q: 'How do I rank search results by meaning?',
    a: 'Embed the documents once, then embed the query with the same model. Sort by descending cosine similarity. With the default normalized vectors, a dot product gives the same ranking.',
  },
  classify: {
    q: 'How do I choose a classification threshold?',
    a: 'Try the question on labeled examples from your own data. Compare false positives and missed matches at several thresholds. Keep the question wording and option order fixed during evaluation.',
  },
  translate: {
    q: 'How does Spanish to Italian translation work?',
    a: 'Lingo translates Spanish into English, then English into Italian. Both steps run locally. The first use downloads two language pairs. The demo shows the combined download estimate.',
  },
  clean: {
    q: 'How can I clean up a long English transcript?',
    a: 'Split the transcript at sentence boundaries into chunks under about 1,000 tokens. Use the same style for each chunk, then join the results and check names and numbers against the recording.',
  },
  emoji: {
    q: 'Can I limit the number of emojis?',
    a: 'Yes. Set `maxEmojis` to cap the sequence. The default limit is 12. Short English sentences with concrete subjects make it easier to check that the symbols fit the message.',
  },
  image: {
    q: 'How much do I need to download to generate an image?',
    a: 'The first download is about 2.85 GB for binary or 3.28 GB for ternary. Both sizes share about 1.87 GB in the browser cache. Start with binary and a 512 × 512 image. Larger images need more GPU memory.',
  },
  tts: {
    q: 'Which voice model should I choose?',
    a: 'Try KittenTTS for a small English download, Kokoro for English, Spanish or French, and Supertonic 3 for 31 languages including Japanese, Portuguese and Korean.',
  },
}

export function modelFaq(model: Model): Question[] {
  const task = taskQuestions[model.slug]
  return [
    ...(task ? [task] : []),
    {
      q: `Does ${model.name} upload my ${model.input}?`,
      a: 'No. Your browser downloads the model files and processes your input locally. The demo works without an account or API key.',
    },
    {
      q: `Which model does ${model.name} use?`,
      a: `${model.weights.baseModel} by ${model.weights.author}. The default weights use ${model.weights.runsOn}.`,
    },
    {
      q: `Does ${model.name} download the weights every time?`,
      a: `The first download depends on the selected configuration (${model.weights.size}). The browser can reuse cached files until you clear them or the browser evicts them. Changing models may require another download.`,
    },
    {
      q: `What does ${model.name} cost?`,
      a: `The demo is free. The runonweb JavaScript code uses the MIT license. The model weights have their own licensing terms (${model.weights.license}).`,
    },
    {
      q: `Does ${model.name} require WebGPU?`,
      a: model.webgpu === 'required'
        ? 'Yes. Use a Chromium browser with WebGPU enabled and a recent GPU. This model has no WebAssembly fallback.'
        : model.webgpu === 'opt-in'
          ? 'No. The demo uses WebAssembly for a smaller download. You can request WebGPU in the SDK.'
          : model.webgpu === 'none'
            ? 'No. You can run this model with WebAssembly in a modern browser.'
            : 'No. WebGPU can speed up inference on supported devices. WebAssembly provides a CPU fallback. Speed and results can vary with the hardware and precision.',
    },
  ]
}

const stripTicks = (s: string) => s.replace(/`/g, '')

const BACKEND_REQUIREMENT: Record<Model['webgpu'], string> = {
  required: 'A Chromium browser with WebGPU',
  recommended: 'WebGPU for speed; any modern browser with WebAssembly works',
  optional: 'Any modern browser with WebAssembly; WebGPU when available',
  'opt-in': 'A modern browser with WebAssembly. WebGPU is optional in the SDK.',
  none: 'Any modern browser with WebAssembly',
}

export const CATALOG_DESCRIPTION =
  `Compare ${models.length} browser AI models by task, download size and WebGPU or WASM inference time. Try speech, image and text demos and check each model’s license.`

export const DOCS_DESCRIPTION =
  'Run AI in the browser with JavaScript. Install runonweb, detect WebGPU support and reuse models with examples for OCR, speech and translation.'

/** Search title without the brand suffix. Falls back to "Speech-to-Text in the browser with Whisper tiny.en". */
export function modelTitle(model: Model): string {
  return MODEL_SEO[model.slug]?.title ?? `${model.task} in the browser with ${model.weights.baseModel}`
}

export function modelDescription(model: Model): string {
  const seo = MODEL_SEO[model.slug]
  if (seo) return seo.description
  const backend =
    model.webgpu === 'none' || model.webgpu === 'opt-in' ? 'WebAssembly' : model.webgpu === 'required' ? 'WebGPU' : 'WebGPU with WASM fallback'
  const d = `${model.description} Free, ${model.weights.license}, ${shortSize(model).replace('~', '')} download, ${backend}.`
  return d.length <= 160 ? d : model.description
}

export function modelJsonLd(model: Model): Array<Record<string, unknown>> {
  const url = absoluteUrl(`/models/${model.slug}`)
  return [
    {
      '@type': 'WebApplication',
      '@id': `${url}#software`,
      name: `${model.name} — ${model.task}`,
      alternateName: model.packagePath,
      description: model.description,
      url,
      applicationCategory: 'DeveloperApplication',
      applicationSubCategory: model.task,
      operatingSystem: 'Cross-platform',
      softwareVersion: SITE.version,
      isPartOf: { '@id': `${SITE.url}/#software` },
      browserRequirements: BACKEND_REQUIREMENT[model.webgpu],
      featureList: model.tagline,
      license: `https://spdx.org/licenses/${SITE.license}.html`,
      isAccessibleForFree: true,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
      mainEntityOfPage: { '@id': `${url}#webpage` },
      isBasedOn: {
        '@type': 'CreativeWork',
        name: model.weights.baseModel,
        url: model.weights.sourceUrl,
        author: { '@type': 'Organization', name: model.weights.author },
        license: model.weights.license,
      },
      image: absoluteUrl(`/og/model-${model.slug}.png`),
      publisher: { '@id': `${SITE.url}/#organization` },
      softwareHelp: { '@type': 'WebPage', url: absoluteUrl(`/docs#${model.slug}`) },
    },
    {
      '@type': 'BreadcrumbList',
      '@id': `${url}#breadcrumb`,
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'Home', item: absoluteUrl('/') },
        { '@type': 'ListItem', position: 2, name: 'Models', item: absoluteUrl('/models') },
        { '@type': 'ListItem', position: 3, name: `${model.name}: ${model.task}`, item: url },
      ],
    },
    {
      '@type': 'FAQPage',
      '@id': `${url}#faq`,
      isPartOf: { '@id': `${url}#webpage` },
      mainEntity: modelFaq(model).map(({ q, a }) => ({
        '@type': 'Question',
        name: q,
        acceptedAnswer: { '@type': 'Answer', text: stripTicks(a) },
      })),
    },
  ]
}

/** Everything a model page passes to <Layout>. */
export function modelSeo(model: Model) {
  return {
    title: modelTitle(model),
    description: modelDescription(model),
    ogImage: `/og/model-${model.slug}.png`,
    ogImageAlt: `${model.name}: ${model.task} in the browser, built on ${model.weights.baseModel}`,
    jsonLd: modelJsonLd(model),
  }
}

function modelList(path: string, items: Model[]) {
  return {
    '@type': 'ItemList',
    '@id': `${absoluteUrl(path)}#list`,
    name: 'runonweb models',
    numberOfItems: items.length,
    itemListElement: items.map((m, i) => ({
      '@type': 'ListItem',
      position: i + 1,
      name: `${m.name} — ${m.task}`,
      url: absoluteUrl(`/models/${m.slug}`),
      item: { '@id': absoluteUrl(`/models/${m.slug}#software`) },
    })),
  }
}

export function catalogJsonLd(): Array<Record<string, unknown>> {
  return [
    modelList('/models', modelGroups.flatMap(modelsByInput)),
    {
      '@type': 'BreadcrumbList',
      '@id': `${absoluteUrl('/models')}#breadcrumb`,
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'Home', item: absoluteUrl('/') },
        { '@type': 'ListItem', position: 2, name: 'Models', item: absoluteUrl('/models') },
      ],
    },
  ]
}

export function homeJsonLd(): Array<Record<string, unknown>> {
  return [
    {
      '@type': 'SoftwareApplication',
      '@id': `${SITE.url}/#software`,
      name: SITE.name,
      description: SITE.description,
      url: absoluteUrl('/'),
      mainEntityOfPage: { '@id': `${SITE.url}/#webpage` },
      applicationCategory: 'DeveloperApplication',
      operatingSystem: 'Cross-platform',
      softwareRequirements: 'WebAssembly or WebGPU, depending on the model',
      softwareHelp: { '@id': absoluteUrl('/docs#article') },
      sameAs: SITE.npm,
      isBasedOn: {
        '@type': 'SoftwareSourceCode',
        name: SITE.name,
        codeRepository: SITE.repository,
        programmingLanguage: 'TypeScript',
        license: `https://spdx.org/licenses/${SITE.license}.html`,
      },
      softwareVersion: SITE.version,
      license: `https://spdx.org/licenses/${SITE.license}.html`,
      isAccessibleForFree: true,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
      image: absoluteUrl('/og/site.png'),
      publisher: { '@id': `${SITE.url}/#organization` },
      featureList: models.map((m) => `${m.task} (${m.packagePath})`).join(', '),
    },
    modelList('/', models),
  ]
}

export function docsJsonLd(): Array<Record<string, unknown>> {
  const url = absoluteUrl('/docs')
  return [
    {
      '@type': 'TechArticle',
      '@id': `${url}#article`,
      headline: 'JavaScript API docs for browser AI models',
      description: DOCS_DESCRIPTION,
      image: absoluteUrl('/og/docs.png'),
      mainEntityOfPage: { '@id': `${url}#webpage` },
      url,
      inLanguage: 'en',
      author: { '@id': `${SITE.url}/#organization` },
      publisher: { '@id': `${SITE.url}/#organization` },
      about: models.map((m) => ({ '@id': absoluteUrl(`/models/${m.slug}#software`) })),
      proficiencyLevel: 'Beginner',
    },
    {
      '@type': 'BreadcrumbList',
      '@id': `${url}#breadcrumb`,
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'Home', item: absoluteUrl('/') },
        { '@type': 'ListItem', position: 2, name: 'Docs', item: url },
      ],
    },
  ]
}

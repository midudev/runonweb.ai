import pkg from '../../../runonweb/package.json' with { type: 'json' }

/** Site-wide SEO constants. Keep in sync with `site` in astro.config.mjs. */
export const SITE = {
  name: 'runonweb',
  url: 'https://runonweb.ai',
  title: 'Free AI tools that run in your browser · runonweb',
  /** ≤155 chars so search results show it whole. */
  description:
    'Try free AI tools for speech, OCR, translation and images in your browser. Add them to your app with open-source JavaScript modules for WebGPU and WASM.',
  locale: 'en_US',
  license: 'MIT',
  /** SDK version used to build the demos, which can be ahead of npm. */
  version: pkg.version,
  repository: 'https://github.com/midudev/runonweb.ai',
  npm: 'https://www.npmjs.com/package/runonweb',
} as const

/** Compose a page title. Home keeps the full brand title; other pages get " · runonweb" appended. */
export function pageTitle(title?: string): string {
  if (!title) return SITE.title
  return title.endsWith(SITE.name) ? title : `${title} · ${SITE.name}`
}

/** Absolute URL for a path. */
export function absoluteUrl(path: string): string {
  return new URL(path, SITE.url).toString()
}

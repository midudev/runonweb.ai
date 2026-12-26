// Rebuild the checked-in UI fonts after a Fontsource update with
// bun scripts/font-subsets.mjs (requires pyftsubset from fonttools[woff]).
import { fileURLToPath } from 'node:url'

const fonts = {
  geist: '@fontsource-variable/geist/files/geist-latin-wght-normal.woff2',
  'geist-mono': '@fontsource/geist-mono/files/geist-mono-latin-400-normal.woff2',
  'geist-pixel': '@fontsource/geist-pixel/files/geist-pixel-latin-400-normal.woff2',
}

// Keep the site's punctuation and accents together with ASCII. Serve the
// original Latin face for other characters in user input and model output.
const common =
  '0020-007E,00A0,00A9,00B2,00B7,00BF,00C7,00C9-00CA,00D1,00D7,00E1,00E7,00E9-00EA,00F1,00F3,2013-2014,2018-201D,2026'

/**
 * @param {keyof typeof fonts} name
 * @returns {NonNullable<ReturnType<typeof import('astro/config').fontProviders.local>['config']>['variants']}
 */
export function fontVariants(name) {
  const weight = name === 'geist' ? '100 900' : '400'
  // Limit the fallback to Latin so icons, CJK and emoji don't trigger a download.
  /** @type {[string, ...string[]]} */
  const latin = [
    'U+0000-00FF',
    'U+0100-036F',
    'U+2000-206F',
    'U+20AC',
    'U+2122',
    'U+2191',
    'U+2193',
    'U+2212',
  ]
  return [
    { src: [fonts[name]], weight, style: 'normal', unicodeRange: latin },
    {
      src: [`./src/assets/fonts/${name}-ui.woff2`],
      weight,
      style: 'normal',
      unicodeRange: ['U+' + common.replaceAll(',', ',U+')],
    },
  ]
}

if (import.meta.main) {
  for (const [name, source] of Object.entries(fonts)) {
    const input = fileURLToPath(import.meta.resolve(source))
    const output = fileURLToPath(new URL(`../src/assets/fonts/${name}-ui.woff2`, import.meta.url))
    await Bun.$`pyftsubset ${input} --flavor=woff2 --unicodes=${common} --output-file=${output}`
  }
}

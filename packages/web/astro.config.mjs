// @ts-check
import { execFileSync } from 'node:child_process';
import { defineConfig, fontProviders } from 'astro/config';
import { fontVariants } from './scripts/font-subsets.mjs';
import sitemap from '@astrojs/sitemap';

import tailwindcss from '@tailwindcss/vite';

const sharedPageFiles = [
  'src/data/models.ts', 'src/data/site.ts', 'src/lib/seo.ts', 'src/layouts/Layout.astro',
  'src/components/SiteHeader.astro', 'src/components/SiteFooter.astro', '../runonweb/package.json',
];

/**
 * Files whose content ends up on a page, so <lastmod> only moves when the page does.
 * @param {string} pathname
 */
function pageSources(pathname) {
  /** @type {Record<string, string>} */
  const pageMap = {
    '/': 'src/pages/index.astro',
    '/models': 'src/pages/models/index.astro',
  };

  const page = pageMap[pathname] ?? `src/pages${pathname}.astro`;

  const files = [page, ...sharedPageFiles];
  if (pathname === '/') files.push(
    'src/data/hero-snippets.ts', 'src/components/HowFlow.astro', 'src/components/HeroCode.astro',
    'src/components/models/ModelCard.astro',
  );
  if (pathname === '/docs') files.push('src/data/docs.ts');
  if (pathname.startsWith('/models/')) {
    files.push('src/components/models/ModelShell.astro', 'src/components/models/Samples.astro');
    const slug = pathname.split('/')[2];
    if (['image', 'ocr', 'classify', 'tts'].includes(slug)) files.push(`../runonweb/src/${slug}/sizes.ts`);
    if (slug === 'tts') files.push('../runonweb/src/tts/voices.ts');
  }
  if (['/docs', '/models/translate'].includes(pathname)) files.push('../runonweb/src/translate/registry.ts');
  return files;
}

/**
 * Last commit date touching `files`, or undefined outside a git checkout.
 * @param {string[]} files
 */
function gitLastmod(files) {
  try {
    const line = execFileSync('git', ['log', '-1', '--format=%cI', '--', ...files], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    return line || undefined;
  } catch {
    return undefined;
  }
}

// A shallow checkout can attribute every file to the same unrelated commit.
function hasHistory() {
  try {
    return execFileSync('git', ['rev-parse', '--is-shallow-repository'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim() === 'false';
  } catch {
    return false;
  }
}
const includeLastmod = hasHistory();

// https://astro.build/config
export default defineConfig({
  site: 'https://runonweb.ai',
  trailingSlash: 'never',
  // Serve UI glyphs first and keep the original Fontsource faces for other
  // Latin text. Astro hashes both and generates metric-matched fallbacks.
  fonts: [
    {
      provider: fontProviders.local(),
      name: 'Geist',
      cssVariable: '--font-geist',
      fallbacks: ['system-ui'],
      options: { variants: fontVariants('geist') },
    },
    {
      provider: fontProviders.local(),
      name: 'Geist Mono',
      cssVariable: '--font-geist-mono',
      fallbacks: ['ui-monospace', 'monospace'],
      options: { variants: fontVariants('geist-mono') },
    },
    {
      provider: fontProviders.local(),
      name: 'Geist Pixel',
      cssVariable: '--font-geist-pixel',
      fallbacks: ['ui-monospace', 'monospace'],
      options: { variants: fontVariants('geist-pixel') },
    },
  ],
  prefetch: {
    prefetchAll: true,
    defaultStrategy: 'hover',
  },
  integrations: [
    sitemap({
      filter: (page) => !page.includes('/og/') && !page.endsWith('.txt') && !/\/404(?:\.html)?$/.test(page),
      serialize(item) {
        if (includeLastmod) item.lastmod = gitLastmod(pageSources(new URL(item.url).pathname));
        return item;
      },
    }),
  ],
  vite: {
    plugins: [tailwindcss()],
    build: {
      // Inline route-specific CSS (including the hero), but keep shared CSS cacheable.
      assetsInlineLimit(path, content) {
        if (path.endsWith('.css')) return content.length < 16 * 1024;
      },
    },
    worker: {
      format: 'es',
    },
    optimizeDeps: {
      exclude: ['@huggingface/transformers', 'onnxruntime-web', 'paddleocr', 'phonemizer', 'runonweb/image'],
    },
  },
});

// @ts-check
import { execFileSync } from 'node:child_process';
import { defineConfig, fontProviders } from 'astro/config';
import sitemap from '@astrojs/sitemap';

import tailwindcss from '@tailwindcss/vite';

const sharedPageFiles = ['src/data/models.ts', 'src/data/site.ts', 'src/lib/seo.ts', 'src/layouts/Layout.astro'];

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
  if (pathname === '/') files.push('src/data/hero-snippets.ts', 'src/components/HowFlow.astro');
  if (pathname === '/docs') files.push('src/data/docs.ts');
  if (pathname.startsWith('/models/')) files.push('src/components/models/ModelShell.astro');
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
  // Self-hosted Geist family (latin subset only), served from the fontsource
  // packages. Astro hashes the files, emits preload links from <Font />, and
  // generates metric-matched fallbacks (size-adjust / ascent-override…) so the
  // system font that shows before the woff2 arrives takes up the same space.
  fonts: [
    {
      provider: fontProviders.local(),
      name: 'Geist',
      cssVariable: '--font-geist',
      fallbacks: ['system-ui'],
      options: {
        variants: [
          { src: ['@fontsource-variable/geist/files/geist-latin-wght-normal.woff2'], weight: '100 900', style: 'normal' },
        ],
      },
    },
    {
      provider: fontProviders.local(),
      name: 'Geist Mono',
      cssVariable: '--font-geist-mono',
      fallbacks: ['ui-monospace', 'monospace'],
      options: {
        variants: [
          { src: ['@fontsource/geist-mono/files/geist-mono-latin-400-normal.woff2'], weight: '400', style: 'normal' },
        ],
      },
    },
    {
      provider: fontProviders.local(),
      name: 'Geist Pixel',
      cssVariable: '--font-geist-pixel',
      fallbacks: ['ui-monospace', 'monospace'],
      options: {
        variants: [
          { src: ['@fontsource/geist-pixel/files/geist-pixel-latin-400-normal.woff2'], weight: '400', style: 'normal' },
        ],
      },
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
    worker: {
      format: 'es',
    },
    optimizeDeps: {
      exclude: ['@huggingface/transformers', 'onnxruntime-web', 'paddleocr', 'phonemizer', 'runonweb/image'],
    },
  },
});

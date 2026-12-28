import { expect, test } from 'bun:test'
import { models } from '../src/data/models.ts'
import { SITE, absoluteUrl } from '../src/data/site.ts'
import { modelSeo } from '../src/lib/seo.ts'

test('each model describes its demo and links to the matching SDK example', () => {
  const titles = new Set()
  const descriptions = new Set()
  for (const model of models) {
    const { title, description, jsonLd } = modelSeo(model)
    titles.add(title)
    descriptions.add(description)
    const app = jsonLd.find((node) => node['@type'] === 'WebApplication')
    expect(app.url).toBe(absoluteUrl(`/models/${model.slug}`))
    expect(app.softwareHelp.url).toBe(absoluteUrl(`/docs#${model.slug}`))
    expect(app.browserRequirements).toBeTruthy()
    expect(app.isBasedOn.url).toBe(model.weights.sourceUrl)
  }
  expect(titles.size).toBe(models.length)
  expect(descriptions.size).toBe(models.length)
})

// Run bun run build before bun test to include the static output in the audit.
const dist = new URL('../dist/', import.meta.url)
const file = (path) => Bun.file(new URL(path, dist))
const sitemap = file('sitemap-0.xml')

test.skipIf(!(await sitemap.exists()))('sitemap, rendered metadata and social images agree', async () => {
  const urls = Array.from((await sitemap.text()).matchAll(/<loc>(.*?)<\/loc>/g), (match) => match[1])
  const routes = ['/', '/docs', '/models', ...models.map((model) => `/models/${model.slug}`)]
  expect(urls.sort()).toEqual(routes.map(absoluteUrl).sort())
  for (const url of urls) {
    const path = new URL(url).pathname.slice(1)
    const html = await file(path ? `${path}/index.html` : 'index.html').text()
    const attributes = (selector, key) => {
      const values = []
      new HTMLRewriter()
        .on(selector, {
          element: (el) => {
            values.push(el.getAttribute(key))
          },
        })
        .transform(html)
      return values
    }
    expect(attributes('link[rel=canonical]', 'href')).toEqual([url])
    expect(attributes('meta[property="og:url"]', 'content')).toEqual([url])
    expect(attributes('meta[name=robots]', 'content')[0]).toMatch(/^index,/)
    const images = attributes('meta[property="og:image"]', 'content')
    expect(images).toHaveLength(1)
    expect(attributes('meta[name="twitter:image"]', 'content')).toEqual(images)
    const image = new URL(images[0])
    expect(image.origin).toBe(SITE.url)
    const header = new DataView(await file(image.pathname.slice(1)).slice(0, 24).arrayBuffer())
    expect([header.getUint32(16), header.getUint32(20)]).toEqual([1200, 630])
    // Only inert download templates may contain an anchor without a URL.
    expect(attributes('a:not([href])', 'download')).toEqual(
      attributes('template a[download]:not([href])', 'download'),
    )
  }
  expect(await file('404.html').text()).toContain('noindex')
})

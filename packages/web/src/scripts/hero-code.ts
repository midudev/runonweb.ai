/**
 * Rotates the hero code panel through one snippet per model.
 * Chips jump to a model and restart the clock; hovering or focusing pauses it.
 * With reduced motion the panel stays put and only responds to chips.
 */
import { onPage } from './lifecycle'

onPage(() => {
const root = document.querySelector<HTMLElement>('[data-hero-code]')

if (root) {
  const slides = [...root.querySelectorAll<HTMLElement>('[data-hero-code-slide]')]
  const chips = [...root.querySelectorAll<HTMLButtonElement>('[data-hero-code-chip]')]
  const title = root.querySelector<HTMLElement>('[data-hero-code-title]')
  const index = root.querySelector<HTMLElement>('[data-hero-code-index]')
  const progress = root.querySelector<HTMLElement>('.hero-code-progress')
  const interval = Number(root.dataset.interval) || 5000
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
  const total = slides.length
  let current = slides.findIndex((s) => s.hasAttribute('data-on'))
  if (current < 0) current = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  let visible = false
  let hovered = false
  let focused = false

  root.style.setProperty('--interval', `${interval}ms`)

  function show(next: number) {
    const i = (next + total) % total
    // Already painted (SSR or this exact chip). Re-applying data-on
    // restarts the typewriter and makes the first snippet play twice.
    if (i === current && slides[i]?.hasAttribute('data-on')) return
    const previous = slides[current]!
    const slide = slides[i]!
    const template = slide.querySelector('template')
    if (template) template.replaceWith(template.content)
    previous.removeAttribute('data-on')
    previous.removeAttribute('data-typed')
    previous.setAttribute('aria-hidden', 'true')
    previous.inert = true
    chips[current]?.setAttribute('aria-pressed', 'false')
    current = i
    slide.setAttribute('data-on', '')
    slide.setAttribute('data-typed', '')
    slide.removeAttribute('aria-hidden')
    slide.inert = false
    chips[current]?.setAttribute('aria-pressed', 'true')
    const chip = chips[current]
    if (chip) {
      root!.style.setProperty('--hue', chip.dataset.hue ?? '')
      if (title) title.textContent = `${chip.textContent?.trim()} · ${chip.title}`
    }
    if (index) index.textContent = `${String(current + 1).padStart(2, '0')} / ${String(total).padStart(2, '0')}`
  }

  function schedule() {
    clearTimeout(timer)
    const paused = reduce || !visible || document.hidden || hovered || focused
    root!.toggleAttribute('data-paused', paused)
    if (paused) return
    root!.setAttribute('data-running', '')
    for (const animation of progress?.getAnimations() ?? []) animation.currentTime = 0
    timer = setTimeout(() => {
      show(current + 1)
      schedule()
    }, interval)
  }

  chips.forEach((chip, i) =>
    chip.addEventListener('click', () => {
      show(i)
      schedule()
    }),
  )

  root.addEventListener('pointerenter', () => { hovered = true; schedule() })
  root.addEventListener('pointerleave', () => { hovered = false; schedule() })
  root.addEventListener('focusin', () => { focused = true; schedule() })
  root.addEventListener('focusout', () => { focused = false; schedule() })
  const observer = new IntersectionObserver(([entry]) => {
    visible = Boolean(entry?.isIntersecting)
    schedule()
  })
  observer.observe(root)
  document.addEventListener('visibilitychange', schedule)
  return () => {
    clearTimeout(timer)
    observer.disconnect()
    document.removeEventListener('visibilitychange', schedule)
  }
}
})

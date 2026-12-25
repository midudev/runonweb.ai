/** Run once per page body, including after Astro client-side navigation. */
export function onPage(init: () => void | (() => void)) {
  let dispose: (() => void) | void
  let activeBody: HTMLElement | undefined
  const run = () => {
    // A module loaded during a navigation can see readyState "complete"
    // before astro:page-load. Binding twice would also run inference twice.
    if (activeBody === document.body) return
    activeBody = document.body
    try {
      dispose?.()
    } catch {
      /* previous page already torn down */
    }
    dispose = init()
  }
  document.addEventListener('astro:page-load', run)
  if (document.readyState === 'complete') queueMicrotask(run)
}

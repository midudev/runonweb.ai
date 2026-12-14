export type TTSSize = 'tiny' | 'small' | 'multi'

export const TTS_SIZES: Record<
  TTSSize,
  { label: string; engine: string; params: string; downloadMB: string; quality: string }
> = {
  tiny: {
    label: 'Tiny',
    engine: 'KittenTTS',
    params: '15M',
    downloadMB: '~28 MB · WASM',
    quality: '8 English voices',
  },
  small: {
    label: 'Small',
    engine: 'Kokoro 82M',
    params: '82M',
    downloadMB: '~326 MB · WASM ~93 MB',
    quality: 'English · Spanish · French',
  },
  multi: {
    label: 'Multi',
    engine: 'Supertonic 3',
    params: '99M',
    downloadMB: '~200 MB · WASM ~207 MB',
    quality: '31 languages · 44.1 kHz',
  },
}

export const DEFAULT_TTS_SIZE: TTSSize = 'small'

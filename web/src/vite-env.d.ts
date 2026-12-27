/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** "static": read exported JSON from public/demo-data/ instead of calling the API. */
  readonly VITE_DATA_MODE?: string
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}

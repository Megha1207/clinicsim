/// <reference types="vitest/config" />
import { copyFileSync, existsSync, rmSync } from 'node:fs'
import { resolve } from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

// The API runs separately in development (`uv run clinicsim serve`); Vite proxies /api to
// it so the browser sees one origin. In production FastAPI serves the built files itself.
const API = process.env.CLINICSIM_API ?? 'http://127.0.0.1:8000'

// The static demo (`npm run build:demo`): VITE_DATA_MODE=static reads public/demo-data/
// instead of the API, and VITE_BASE is the sub-path it is served from (/clinicsim/ on
// GitHub Pages).
const STATIC = process.env.VITE_DATA_MODE === 'static'
const BASE = process.env.VITE_BASE ?? '/'

/** Static demo: GitHub Pages answers a path it has no file for (a deep link such as
 *  /clinicsim/runs/12) with 404.html, so make that the app too; the router takes it from
 *  there. API build: leave the demo data out, FastAPI serves the real thing. */
function staticHosting(): Plugin {
  let outDir = 'dist'
  return {
    name: 'clinicsim-static-hosting',
    apply: 'build',
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir)
    },
    closeBundle() {
      if (STATIC) copyFileSync(resolve(outDir, 'index.html'), resolve(outDir, '404.html'))
      else if (existsSync(resolve(outDir, 'demo-data'))) rmSync(resolve(outDir, 'demo-data'), { recursive: true })
    },
  }
}

export default defineConfig({
  base: BASE,
  plugins: [react(), staticHosting()],
  server: {
    proxy: STATIC ? undefined : { '/api': API },
    // The dashboard's tests read the golden report (../tests/golden) to compare the page with
    // render_report's output. Allow that directory only, besides the app itself.
    fs: { allow: ['.', '../tests/golden'] },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: false,
  },
})

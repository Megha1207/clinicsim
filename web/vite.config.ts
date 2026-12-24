/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The API runs separately in development (`uv run clinicsim serve`); Vite proxies /api to
// it so the browser sees one origin. In production FastAPI serves the built files itself.
const API = process.env.CLINICSIM_API ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': API },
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

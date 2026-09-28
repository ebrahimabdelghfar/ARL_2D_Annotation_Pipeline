import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Ports differ from the 3D annotator's (8000 / 5173) so both tools can run at once.
const serve = {
  host: '0.0.0.0',
  port: 5183,
  allowedHosts: true as const,
  proxy: {
    '/api': {
      target: 'http://127.0.0.1:8010',
      changeOrigin: true,
    }
  }
}

export default defineConfig({
  plugins: [react()],
  server: serve,
  preview: serve,
})

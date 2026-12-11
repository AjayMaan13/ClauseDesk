import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // Same origin in development, so the API needs no CORS rules.
  server: { proxy: { '/api': process.env.API_URL ?? 'http://localhost:8000' } },
})

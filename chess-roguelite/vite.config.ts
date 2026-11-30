import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Online mode talks to server/online-server.mjs (`npm start`); in
// development and preview Vite forwards /api to it. https://vite.dev/config/
// The proxy drops Origin: the game server refuses cross-origin POSTs, and the dev page's
// origin (port 5173) differs from the server's.
const api = { '/api': { target: `http://localhost:${process.env.ONLINE_PORT ?? 8787}`, changeOrigin: true,
  configure: (proxy: { on: (event: 'proxyReq', listener: (request: { removeHeader: (name: string) => void }) => void) => void }) => proxy.on('proxyReq', request => request.removeHeader('origin')) } }
export default defineConfig({
  plugins: [react()],
  server: { proxy: api },
  preview: { proxy: api },
})

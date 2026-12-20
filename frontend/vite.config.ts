import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
// port 3000 matches the backend's default CORS_ORIGINS=http://localhost:3000 (no backend change needed)
export default defineConfig({ plugins: [react()], server: { port: 3000, strictPort: true } })

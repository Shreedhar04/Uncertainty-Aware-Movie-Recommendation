import type { RecResp } from './types'
const BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? 'http://localhost:8000'
export class ApiError extends Error {}
async function call<T>(path: string, body?: unknown): Promise<T> {
  let res: Response
  try {
    res = await fetch(BASE + path, { method: body ? 'POST' : 'GET', headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined })
  } catch { throw new ApiError(`Cannot reach the backend at ${BASE}. Is it running, and is this origin in CORS_ORIGINS?`) }
  const j = await res.json().catch(() => null)
  if (!res.ok) throw new ApiError(j?.error?.message ?? (Array.isArray(j?.detail) ? j.detail[0]?.msg : null) ?? `Backend error ${res.status}`)
  return j as T
}
export const recommend = (ratings: { item: number; rating: number }[], userKey: string, round: number, k = 12) =>
  call<RecResp>('/recommend', { ratings, k, user_key: userKey, round })
export const sendFeedback = (f: { user: string; item: number; event: 'rating' | 'click'; rating?: number; strategy?: string; explore?: boolean; slot?: number | null; request_id?: string }) =>
  call<{ status: string }>('/feedback', f)
export const health = () => call<Record<string, unknown>>('/health')

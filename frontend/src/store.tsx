import { createContext, useContext, useEffect, useState, useCallback, useRef, type ReactNode } from 'react'
import type { Movie, RecResp } from './types'
import * as api from './api'
const ls = <T,>(k: string, d: T): T => { try { return JSON.parse(localStorage.getItem(k) ?? '') as T } catch { return d } }
type Ctx = { movies: Movie[]; byId: Map<number, Movie>; ratings: Record<number, number>; recs: RecResp | null; loading: boolean; error: string | null; rate: (id: number, r: number) => Promise<void>; unrate: (id: number) => void; refresh: () => Promise<void> }
const C = createContext<Ctx>(null!)
export const useApp = () => useContext(C)
export function Provider({ children }: { children: ReactNode }) {
  const [movies, setMovies] = useState<Movie[]>([])
  const [ratings, setRatings] = useState<Record<number, number>>(() => ls('ratings', {}))
  const [recs, setRecs] = useState<RecResp | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const userKey = useRef(ls<string>('userKey', '') || 'web-' + Math.random().toString(36).slice(2, 10))
  const round = useRef(0)
  const latest = useRef(ratings); latest.current = ratings
  useEffect(() => { localStorage.setItem('userKey', JSON.stringify(userKey.current)) }, [])
  useEffect(() => { localStorage.setItem('ratings', JSON.stringify(ratings)) }, [ratings])
  useEffect(() => { fetch('/catalog.json').then(r => r.json()).then(setMovies).catch(() => setError('catalog.json missing - run scripts/build_catalog.py')) }, [])
  const refresh = useCallback(async () => {
    setLoading(true); setError(null)
    try { setRecs(await api.recommend(Object.entries(latest.current).map(([item, rating]) => ({ item: +item, rating })), userKey.current, round.current++)) }
    catch (e) { setError((e as Error).message) } finally { setLoading(false) }
  }, [])
  useEffect(() => { refresh() }, [refresh])
  const rate = async (id: number, r: number) => {
    if (!Number.isInteger(r) || r < 1 || r > 5) { setError('Rating must be 1-5 stars'); return }
    latest.current = { ...latest.current, [id]: r }; setRatings(latest.current)
    const shown = recs?.items.find(i => +i.item === id)
    try { // exact FeedbackRequest schema from openapi.json
      await api.sendFeedback({ user: userKey.current, item: id, event: 'rating', rating: r, strategy: recs?.strategy_served, explore: shown?.explore, slot: shown?.slot, request_id: recs?.request_id })
    } catch (e) { setError((e as Error).message) }
    await refresh()
  }
  const unrate = (id: number) => { const { [id]: _, ...rest } = latest.current; latest.current = rest; setRatings(rest); refresh() }
  const byId = new Map(movies.map(m => [m.id, m]))
  return <C.Provider value={{ movies, byId, ratings, recs, loading, error, rate, unrate, refresh }}>{children}</C.Provider>
}

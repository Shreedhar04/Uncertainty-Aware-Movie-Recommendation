import { RefreshCw } from 'lucide-react'
import { useApp } from '../store'
import { MovieCard } from '../components/ui'
const stageInfo = { cold: [1, 'Cold: rate a few movies to teach the model your taste'], warming: [2, 'Warming up: the model is learning your taste'], warm: [3, 'Warm: personalised from your ratings'] } as const
export default function Recs() {
  const { recs, loading, refresh, byId } = useApp()
  const std = recs?.items.map(i => i.std) ?? []
  const [n, txt] = recs ? stageInfo[recs.stage] : [0, '']
  return <div className="mx-auto max-w-7xl px-4 py-8">
    <div className="mb-6 flex flex-wrap items-center gap-4"><h2 className="mr-auto text-2xl font-bold">Your Recommendations</h2>
      <button onClick={refresh} className="flex items-center gap-2 rounded-md bg-white/10 px-3 py-2 text-sm hover:bg-white/20"><RefreshCw size={16} className={loading ? 'animate-spin' : ''} />Refresh</button></div>
    {recs && <div className="mb-8 rounded-xl bg-panel p-4 ring-1 ring-white/5"><div className="mb-2 flex gap-1">{[1, 2, 3].map(i => <div key={i} className={`h-2 flex-1 rounded ${i <= n ? 'bg-accent' : 'bg-white/10'}`} />)}</div>
      <p className="text-sm">{txt} · <span className="text-zinc-400">{recs.n_ratings} ratings · strategy: {recs.strategy_served}</span></p></div>}
    {!recs && loading && <p className="py-20 text-center text-zinc-400">Loading recommendations…</p>}
    {recs && !recs.items.length && <p className="py-20 text-center text-zinc-400">The backend returned no recommendations.</p>}
    {recs && <div className={`grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 transition ${loading ? 'opacity-50' : ''}`}>{recs.items.map(r => {
      const id = +r.item, m = byId.get(id) ?? { id, title: r.title ?? `Movie ${id}`, year: null, genres: r.genres, avg: null, n: 0, poster: null }
      return <MovieCard key={id} m={{ ...m, genres: m.genres.length ? m.genres : r.genres }} rec={r} allStd={std} />})}</div>}</div>
}

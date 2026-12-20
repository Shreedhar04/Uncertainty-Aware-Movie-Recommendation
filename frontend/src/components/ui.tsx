import { useState } from 'react'
import { Star, Film, Compass } from 'lucide-react'
import type { Movie, Rec } from '../types'
import { useApp } from '../store'

export function Stars({ value, onRate }: { value?: number; onRate: (n: number) => void }) {
  const [h, setH] = useState(0)
  return <div className="flex" onMouseLeave={() => setH(0)}>{[1, 2, 3, 4, 5].map(n =>
    <button key={n} aria-label={`${n} stars`} onMouseEnter={() => setH(n)} onClick={() => onRate(n)} className="p-0.5 transition hover:scale-125">
      <Star size={18} className={(h || value || 0) >= n ? 'fill-amber-400 text-amber-400' : 'text-zinc-600'} /></button>)}</div>
}

export function Poster({ m }: { m: { title: string; poster: string | null } }) {
  const [bad, setBad] = useState(false)
  if (!m.poster || bad) return <div className="flex aspect-[2/3] flex-col items-center justify-center gap-2 bg-gradient-to-br from-slate-800 to-zinc-900 p-3 text-center"><Film className="text-zinc-500" /><span className="text-sm text-zinc-400">{m.title}</span></div>
  return <img src={m.poster} alt={m.title} loading="lazy" referrerPolicy="no-referrer" onError={() => setBad(true)} className="aspect-[2/3] w-full object-cover" />
}

const Chip = ({ label, v, cls = '' }: { label: string; v: string; cls?: string }) =>
  <div className={`rounded-md bg-white/5 px-2 py-1 text-xs ${cls}`}><div className="text-[10px] uppercase tracking-wide text-zinc-500">{label}</div>{v}</div>

// Uncertainty: the backend gives `std` (stars). It defines no thresholds, so the level is RELATIVE to the current list (terciles).
export function level(std: number, all: number[]) {
  const s = [...all].sort((a, b) => a - b), r = s.indexOf(std) / Math.max(1, s.length - 1)
  return r < 1 / 3 ? ['Low', 'bg-emerald-500', 'More certain'] : r < 2 / 3 ? ['Medium', 'bg-amber-500', 'Moderately certain'] : ['High', 'bg-rose-500', 'Less certain']
}

export function MovieCard({ m, rec, allStd = [] }: { m: Movie; rec?: Rec; allStd?: number[] }) {
  const { ratings, rate } = useApp()
  const mine = ratings[m.id]
  const lv = rec ? level(rec.std, allStd) : null
  return <article className="group relative overflow-hidden rounded-xl bg-panel ring-1 ring-white/5 transition duration-300 hover:-translate-y-1 hover:ring-white/20 hover:shadow-2xl hover:shadow-black">
    <div className="relative"><Poster m={m} />
      {rec?.explore && <span className="absolute left-2 top-2 flex items-center gap-1 rounded-full bg-violet-600 px-2 py-0.5 text-xs font-semibold"><Compass size={12} />Something different</span>}</div>
    <div className="space-y-2 p-3">
      <h3 className="line-clamp-1 font-semibold" title={m.title}>{m.title}</h3>
      <p className="line-clamp-1 text-xs text-zinc-400">{m.year ?? '—'} · {m.genres.join(', ') || '—'}</p>
      <div className="flex flex-wrap gap-1.5">
        {m.avg != null && <Chip label="MovieLens avg" v={`${m.avg.toFixed(2)} ★ (${m.n})`} />}
        {rec && <Chip label="Predicted" v={`${rec.predicted_rating.toFixed(2)} ★`} cls="text-sky-300" />}
        {mine && <Chip label="Your rating" v={`${mine} ★`} cls="text-amber-300" />}</div>
      {rec && lv && <div title={`posterior std = ${rec.std.toFixed(3)} stars`}>
        <div className="flex justify-between text-xs"><span>Uncertainty: <b>{lv[0]}</b></span><span className="text-zinc-400">±{rec.std.toFixed(2)}★</span></div>
        <div className="mt-1 h-1.5 rounded bg-white/10"><div className={`h-full rounded ${lv[1]}`} style={{ width: `${Math.min(100, (rec.std / Math.max(...allStd)) * 100)}%` }} /></div>
        <p className="mt-1 text-[10px] text-zinc-500">{lv[2]} · relative to this list</p></div>}
      <Stars value={mine} onRate={n => rate(m.id, n)} />
    </div></article>
}

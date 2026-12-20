import { useMemo, useState } from 'react'
import { useApp } from '../store'
import { MovieCard } from '../components/ui'
const PER = 24
export default function Browse({ q }: { q: string }) {
  const { movies } = useApp()
  const [genre, setGenre] = useState(''), [sort, setSort] = useState('n'), [page, setPage] = useState(0)
  const genres = useMemo(() => [...new Set(movies.flatMap(m => m.genres))].sort(), [movies])
  const list = useMemo(() => {
    const s = q.toLowerCase(), f = movies.filter(m => (!genre || m.genres.includes(genre)) && m.title.toLowerCase().includes(s))
    const key: Record<string, (a: any, b: any) => number> = { n: (a, b) => b.n - a.n, avg: (a, b) => (b.avg ?? 0) - (a.avg ?? 0), year: (a, b) => (b.year ?? 0) - (a.year ?? 0), title: (a, b) => a.title.localeCompare(b.title) }
    return f.sort(key[sort])
  }, [movies, q, genre, sort])
  const pages = Math.max(1, Math.ceil(list.length / PER)), p = Math.min(page, pages - 1)
  const sel = 'rounded-md bg-panel px-3 py-2 text-sm ring-1 ring-white/10'
  return <div className="mx-auto max-w-7xl px-4 py-8">
    <div className="mb-6 flex flex-wrap items-center gap-3"><h2 className="mr-auto text-2xl font-bold">Browse Movies <span className="text-sm font-normal text-zinc-500">{list.length} titles</span></h2>
      <select className={sel} value={genre} onChange={e => { setGenre(e.target.value); setPage(0) }}><option value="">All genres</option>{genres.map(g => <option key={g}>{g}</option>)}</select>
      <select className={sel} value={sort} onChange={e => setSort(e.target.value)}><option value="n">Most rated</option><option value="avg">Highest avg</option><option value="year">Newest</option><option value="title">A–Z</option></select></div>
    {!list.length ? <p className="py-20 text-center text-zinc-400">No movies match your search.</p> :
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">{list.slice(p * PER, p * PER + PER).map(m => <MovieCard key={m.id} m={m} />)}</div>}
    <div className="mt-8 flex items-center justify-center gap-4"><button disabled={p === 0} onClick={() => setPage(p - 1)} className="rounded bg-panel px-4 py-2 disabled:opacity-30">Prev</button><span className="text-sm text-zinc-400">{p + 1} / {pages}</span><button disabled={p >= pages - 1} onClick={() => setPage(p + 1)} className="rounded bg-panel px-4 py-2 disabled:opacity-30">Next</button></div></div>
}

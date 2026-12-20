import { Clapperboard, Search } from 'lucide-react'
const tabs = [['home', 'Home'], ['browse', 'Browse Movies'], ['recs', 'Get Recommendations'], ['ratings', 'My Ratings']]
export default function Navbar({ page, go, q, setQ }: { page: string; go: (p: string) => void; q: string; setQ: (s: string) => void }) {
  return <header className="sticky top-0 z-20 border-b border-white/10 bg-ink/80 backdrop-blur"><div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4 px-4 py-3">
    <button onClick={() => go('home')} className="flex items-center gap-2 font-extrabold"><Clapperboard className="text-accent" />UA·Movies</button>
    <nav className="flex gap-1 text-sm">{tabs.map(([k, l]) => <button key={k} onClick={() => go(k)} className={`rounded-md px-3 py-1.5 transition ${page === k ? 'bg-white/10 text-white' : 'text-zinc-400 hover:text-white'}`}>{l}</button>)}</nav>
    <label className="ml-auto flex items-center gap-2 rounded-full bg-white/10 px-3 py-1.5"><Search size={16} />
      <input value={q} onChange={e => { setQ(e.target.value); go('browse') }} placeholder="Search movies…" className="w-44 bg-transparent text-sm outline-none" /></label></div></header>
}

import { useEffect, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import Navbar from './components/Navbar'
import Home from './pages/Home'
import Browse from './pages/Browse'
import Recs from './pages/Recs'
import Ratings from './pages/Ratings'
import { useApp } from './store'
const pageFromHash = () => location.hash.replace('#/', '') || 'home'
export default function App() {
  const [page, setPage] = useState(pageFromHash()), [q, setQ] = useState('')
  const { error } = useApp()
  useEffect(() => { const f = () => setPage(pageFromHash()); addEventListener('hashchange', f); return () => removeEventListener('hashchange', f) }, [])
  const go = (p: string) => { location.hash = '/' + p; window.scrollTo(0, 0) }
  return <><Navbar page={page} go={go} q={q} setQ={setQ} />
    {error && <div className="mx-auto mt-4 flex max-w-7xl items-center gap-2 rounded-lg bg-rose-950 px-4 py-3 text-sm text-rose-200"><AlertTriangle size={16} />{error}</div>}
    {page === 'browse' ? <Browse q={q} /> : page === 'recs' ? <Recs /> : page === 'ratings' ? <Ratings go={go} /> : <Home go={go} />}
    <footer className="mt-16 border-t border-white/10 py-6 text-center text-xs text-zinc-500">MovieLens 100K · Poster links from babu-thomas/movielens-posters (MIT; images originate from IMDb) · Uncertainty = posterior std from the BPMF backend</footer></>
}

import { useApp } from '../store'
import { MovieCard } from '../components/ui'
export default function Ratings({ go }: { go: (p: string) => void }) {
  const { ratings, byId, unrate } = useApp()
  const ids = Object.keys(ratings).map(Number).filter(id => byId.has(id))
  return <div className="mx-auto max-w-7xl px-4 py-8"><h2 className="mb-6 text-2xl font-bold">My Ratings <span className="text-sm font-normal text-zinc-500">{ids.length}</span></h2>
    {!ids.length ? <p className="py-20 text-center text-zinc-400">You haven't rated anything yet. <button className="text-accent underline" onClick={() => go('browse')}>Browse movies</button></p> :
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">{ids.map(id => <div key={id}><MovieCard m={byId.get(id)!} /><button onClick={() => unrate(id)} className="mt-1 w-full text-xs text-zinc-500 hover:text-rose-400">Remove rating</button></div>)}</div>}</div>
}

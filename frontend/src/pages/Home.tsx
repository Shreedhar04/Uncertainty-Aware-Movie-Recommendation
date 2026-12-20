import { Brain, Sparkles, Target } from 'lucide-react'
import { useApp } from '../store'
export default function Home({ go }: { go: (p: string) => void }) {
  const { movies } = useApp(); const posters = movies.filter(m => m.poster).slice(0, 14)
  return <section className="relative overflow-hidden">
    <div className="absolute inset-0 -z-10 grid grid-cols-7 gap-2 opacity-20 blur-[2px]">{posters.map(m => <img key={m.id} src={m.poster!} referrerPolicy="no-referrer" className="aspect-[2/3] w-full object-cover" />)}</div>
    <div className="absolute inset-0 -z-10 bg-gradient-to-t from-ink via-ink/80 to-ink/40" />
    <div className="mx-auto max-w-4xl px-4 py-28 text-center">
      <h1 className="text-4xl font-extrabold tracking-tight sm:text-6xl">Uncertainty-Aware <span className="text-accent">Movie Recommendation</span></h1>
      <p className="mx-auto mt-6 max-w-2xl text-lg text-zinc-300">Bayesian matrix factorization doesn't just guess what you'll like — it tells you how sure it is. Rate a few movies and watch predictions sharpen as the model's uncertainty shrinks.</p>
      <div className="mt-8 flex justify-center gap-3"><button onClick={() => go('browse')} className="rounded-lg bg-accent px-6 py-3 font-semibold transition hover:brightness-110">Browse Movies</button>
        <button onClick={() => go('recs')} className="rounded-lg bg-white/10 px-6 py-3 font-semibold transition hover:bg-white/20">Get Recommendations</button></div>
      <div className="mt-16 grid gap-4 text-left sm:grid-cols-3">{[[Brain, 'Predicts + doubts', 'Every prediction comes with a posterior standard deviation.'], [Target, 'Learns your taste', 'Your ratings update your taste vector instantly.'], [Sparkles, 'Explores wisely', 'Uncertain picks are flagged "Something different".']].map(([I, t, d]: any) => <div key={t} className="rounded-xl bg-panel/80 p-5 ring-1 ring-white/5"><I className="mb-2 text-accent" /><b>{t}</b><p className="text-sm text-zinc-400">{d}</p></div>)}</div>
    </div></section>
}

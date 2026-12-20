export type Movie = { id: number; title: string; year: number | null; genres: string[]; avg: number | null; n: number; poster: string | null }
export type Rec = { item: number | string; title: string | null; genres: string[]; rank: number; predicted_rating: number; std: number; explore: boolean; slot?: number | null }
export type RecResp = { request_id: string; n_ratings: number; stage: 'cold' | 'warming' | 'warm'; strategy_served: string; explore_active: boolean; items: Rec[] }

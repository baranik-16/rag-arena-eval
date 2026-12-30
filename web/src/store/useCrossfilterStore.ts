/** F13 — Global Crossfilter Store synchronizing brushes & selections across charts. */

import { create } from 'zustand';
import type { LeaderboardRow, StrategyFamily } from '../lib/api';

export const DATASET_TEST_COUNTS: Record<string, number> = {
  scifact: 300,
  fiqa: 648,
  nfcorpus: 323,
  hotpotqa: 1000,
  qasper: 1372,
};

export const TOTAL_TEST_QUERIES = 3643;

export interface CrossfilterState {
  datasets: string[];
  families: StrategyFamily[];
  latencyRange: [number, number] | null;
  ndcgRange: [number, number] | null;
  failureCategory: string | null;
  sourceLabel: string | null;

  toggleDataset: (ds: string, source?: string) => void;
  toggleFamily: (fam: StrategyFamily, source?: string) => void;
  setLatencyRange: (range: [number, number] | null, source?: string) => void;
  setNdcgRange: (range: [number, number] | null, source?: string) => void;
  setFailureCategory: (cat: string | null, source?: string) => void;
  clearAll: () => void;
}

export function countActiveFilters(s: Pick<CrossfilterState, 'datasets' | 'families' | 'latencyRange' | 'ndcgRange' | 'failureCategory'>): number {
  let n = 0;
  if (s.datasets.length > 0) n += s.datasets.length;
  if (s.families.length > 0) n += s.families.length;
  if (s.latencyRange) n += 1;
  if (s.ndcgRange) n += 1;
  if (s.failureCategory) n += 1;
  return n;
}

export function queriesInScope(datasets: readonly string[]): number {
  if (datasets.length === 0) return TOTAL_TEST_QUERIES;
  return datasets.reduce((sum, ds) => sum + (DATASET_TEST_COUNTS[ds] ?? 0), 0);
}

export function matchesPipelineFilter(
  row: Pick<LeaderboardRow, 'family' | 'latency_p95_ms' | 'ndcg@10'>,
  state: Pick<CrossfilterState, 'families' | 'latencyRange' | 'ndcgRange'>,
): boolean {
  if (state.families.length > 0 && !state.families.includes(row.family)) return false;
  if (state.latencyRange) {
    const [lo, hi] = state.latencyRange;
    if (row.latency_p95_ms < lo || row.latency_p95_ms > hi) return false;
  }
  if (state.ndcgRange) {
    const [lo, hi] = state.ndcgRange;
    if (row['ndcg@10'] < lo || row['ndcg@10'] > hi) return false;
  }
  return true;
}

export const useCrossfilterStore = create<CrossfilterState>((set) => ({
  datasets: [],
  families: [],
  latencyRange: null,
  ndcgRange: null,
  failureCategory: null,
  sourceLabel: null,

  toggleDataset: (ds, source) =>
    set((s) => ({
      datasets: s.datasets.includes(ds) ? s.datasets.filter((d) => d !== ds) : [...s.datasets, ds],
      sourceLabel: source ?? s.sourceLabel,
    })),

  toggleFamily: (fam, source) =>
    set((s) => ({
      families: s.families.includes(fam) ? s.families.filter((f) => f !== fam) : [...s.families, fam],
      sourceLabel: source ?? s.sourceLabel,
    })),

  setLatencyRange: (range, source) => set({ latencyRange: range, sourceLabel: source ?? null }),
  setNdcgRange: (range, source) => set({ ndcgRange: range, sourceLabel: source ?? null }),
  setFailureCategory: (cat, source) => set({ failureCategory: cat, sourceLabel: source ?? null }),

  clearAll: () =>
    set({
      datasets: [],
      families: [],
      latencyRange: null,
      ndcgRange: null,
      failureCategory: null,
      sourceLabel: null,
    }),
}));

/** Pure command parser & fuzzy matcher for F2 Command Palette. */

import type { ScreenId } from '../store/useArenaStore';

export type ParsedCommandAction =
  | { type: 'navigate'; screen: ScreenId; label: string }
  | { type: 'compare'; pipelineA: string; pipelineB: string; dataset: string; label: string }
  | { type: 'goto_query'; queryId: string; dataset?: string; label: string }
  | { type: 'set_metric'; metric: string; label: string }
  | { type: 'set_dataset'; dataset: string; label: string }
  | { type: 'set_dimmer'; dimmer: number; label: string }
  | { type: 'toggle_stop_motion'; label: string }
  | { type: 'export_board'; label: string };

const PIPELINE_ALIASES: Record<string, string> = {
  bm25: 'bm25_default',
  bm25_default: 'bm25_default',
  bm25_tuned: 'bm25_tuned',
  bm25_rm3: 'bm25_rm3',
  rm3: 'bm25_rm3',
  tfidf: 'tfidf',
  dense: 'dense_bge_small',
  bge: 'dense_bge_small',
  dense_bge_small: 'dense_bge_small',
  e5: 'dense_e5_small',
  gte: 'dense_gte_small',
  minilm: 'dense_minilm',
  hybrid: 'hybrid_zscore_bge',
  zscore: 'hybrid_zscore_bge',
  hybrid_zscore_bge: 'hybrid_zscore_bge',
  minmax: 'hybrid_minmax_bge',
  rrf: 'hybrid_rrf_bge',
  rerank: 'hybrid_rrf_bge_rerank',
  hybrid_rrf_bge_rerank: 'hybrid_rrf_bge_rerank',
  optuna: 'optuna_best_hybrid',
  finetuned: 'finetuned_hybrid_ce',
};

const VALID_DATASETS = ['macro', 'scifact', 'fiqa', 'nfcorpus', 'hotpotqa', 'qasper'];

const METRIC_ALIASES: Record<string, string> = {
  ndcg: 'ndcg@10',
  'ndcg@10': 'ndcg@10',
  recall: 'recall@10',
  'recall@10': 'recall@10',
  mrr: 'mrr@10',
  'mrr@10': 'mrr@10',
  full_support: 'full_support_recall@10',
  'full_support_recall@10': 'full_support_recall@10',
  f1: 'token_f1',
  token_f1: 'token_f1',
  faithfulness: 'faithfulness',
  latency: 'latency_p95_ms',
  latency_p95_ms: 'latency_p95_ms',
  cost: 'cost_usd_per_10k',
  cost_usd_per_10k: 'cost_usd_per_10k',
};

export function resolvePipelineAlias(token: string): string | null {
  const key = token.trim().toLowerCase();
  if (PIPELINE_ALIASES[key]) return PIPELINE_ALIASES[key];
  const prefixMatch = Object.keys(PIPELINE_ALIASES).find((k) => k.startsWith(key));
  return prefixMatch ? PIPELINE_ALIASES[prefixMatch] : null;
}

/** Parse structured command strings typed in Ctrl+K palette. */
export function parseStructuredCommand(raw: string): ParsedCommandAction | null {
  const input = raw.trim();
  if (!input) return null;
  const low = input.toLowerCase();

  // 1. "compare <p1> <p2> [on <dataset>]"
  const cmpMatch = low.match(/^compare\s+([a-z0-9_-]+)\s+(?:vs\s+|and\s+)?([a-z0-9_-]+)(?:\s+on\s+([a-z0-9_-]+))?$/);
  if (cmpMatch) {
    const p1 = resolvePipelineAlias(cmpMatch[1]);
    const p2 = resolvePipelineAlias(cmpMatch[2]);
    const ds = cmpMatch[3] && VALID_DATASETS.includes(cmpMatch[3]) ? cmpMatch[3] : 'macro';
    if (p1 && p2) {
      return {
        type: 'compare',
        pipelineA: p1,
        pipelineB: p2,
        dataset: ds,
        label: `Compare ${p1} vs ${p2} on ${ds}`,
      };
    }
  }

  // 2. "go to query <id>" or "query <id>"
  const qMatch = input.match(/^(?:go\s+to\s+query|query)\s+([A-Za-z0-9_.:-]+)(?:\s+in\s+([a-z]+))?$/i);
  if (qMatch) {
    const ds = qMatch[2] && VALID_DATASETS.includes(qMatch[2].toLowerCase()) ? qMatch[2].toLowerCase() : undefined;
    return {
      type: 'goto_query',
      queryId: qMatch[1],
      dataset: ds,
      label: `Open query ${qMatch[1]}${ds ? ` (${ds})` : ''}`,
    };
  }

  // 3. "set metric <metric>"
  const mMatch = low.match(/^set\s+metric\s+([a-z0-9_@]+)$/);
  if (mMatch && METRIC_ALIASES[mMatch[1]]) {
    const metric = METRIC_ALIASES[mMatch[1]];
    return { type: 'set_metric', metric, label: `Set Arena metric to ${metric}` };
  }

  // 4. "set dataset <dataset>"
  const dMatch = low.match(/^set\s+dataset\s+([a-z0-9_]+)$/);
  if (dMatch && VALID_DATASETS.includes(dMatch[1])) {
    return { type: 'set_dataset', dataset: dMatch[1], label: `Switch Arena dataset to ${dMatch[1]}` };
  }

  // 5. "dimmer <0..100>"
  const dimMatch = low.match(/^dimmer\s+(\d{1,3})%?$/);
  if (dimMatch) {
    const pct = Math.max(0, Math.min(100, Number(dimMatch[1])));
    return { type: 'set_dimmer', dimmer: pct / 100, label: `Set theme dimmer to ${pct}%` };
  }

  // 6. "export board" / "export notebook"
  if (/^export\s+(board|notebook)$/.test(low)) {
    return { type: 'export_board', label: 'Export Investigation Board to JSON' };
  }

  // 7. "stop motion" / "resume motion"
  if (/^(stop|toggle|resume)\s+motion$/.test(low)) {
    return { type: 'toggle_stop_motion', label: 'Toggle Stop Motion mode' };
  }

  return null;
}

/** Lightweight subsequence + token fuzzy match score (higher is better, 0 = no match). */
export function fuzzyScore(query: string, target: string): number {
  const q = query.trim().toLowerCase();
  if (!q) return 1;
  const t = target.toLowerCase();
  if (t === q) return 100;
  if (t.startsWith(q)) return 85;
  if (t.includes(q)) return 65;

  // Token overlap
  const qTokens = q.split(/\s+/).filter(Boolean);
  if (qTokens.length > 1 && qTokens.every((tok) => t.includes(tok))) {
    return 55;
  }

  // Subsequence match
  let qi = 0;
  let consecutive = 0;
  let maxConsec = 0;
  for (let ti = 0; ti < t.length && qi < q.length; ti++) {
    if (t[ti] === q[qi]) {
      qi++;
      consecutive++;
      if (consecutive > maxConsec) maxConsec = consecutive;
    } else {
      consecutive = 0;
    }
  }
  return qi === q.length ? 20 + maxConsec * 4 : 0;
}

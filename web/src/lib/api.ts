/** Typed API client for RAG Arena FastAPI backend. */

const API_BASE = import.meta.env.VITE_API_BASE || '/api';

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const txt = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status}: ${txt}`);
  }
  return res.json() as Promise<T>;
}

export type StrategyFamily =
  | 'lexical'
  | 'dense'
  | 'hybrid'
  | 'reranked'
  | 'finetuned'
  | 'routed'
  | 'oracle'
  | 'chunked';

export interface HealthData {
  status: string;
  mode: 'full_local' | 'demo_pack';
  local_raw_available: boolean;
  local_indexes_available: boolean;
  router_model_loaded: boolean;
  artifacts_count: number;
}

export interface OverviewData {
  headline: string;
  italic_word: string;
  stats: {
    n_datasets: number;
    n_documents: number;
    n_pipelines: number;
    n_test_queries: number;
    best_macro_ndcg10: number;
    best_pipeline_id: string;
    best_pipeline_name: string;
    best_pipeline_latency_ms: number;
    router_ndcg10: number;
    router_latency_savings_pct: number;
    validated_judge_auc: number;
  };
  headline_finding: {
    title: string;
    summary: string;
    highlights: Array<{
      label: string;
      value: string;
      metric: string;
      family: StrategyFamily;
    }>;
  };
}

export interface LeaderboardRow {
  rank: number;
  pipeline: string;
  display_name: string;
  family: StrategyFamily;
  'ndcg@10': number;
  'mrr@10': number | null;
  'map@100': number | null;
  'recall@10': number | null;
  'recall@100': number | null;
  'full_support_recall@10': number | null;
  latency_p50_ms: number;
  latency_p95_ms: number;
  cost_usd_per_10k: number;
  is_pareto?: boolean;
  ci_low?: number | null;
  ci_high?: number | null;
  token_f1?: number | null;
  exact_match?: number | null;
  faithfulness?: number | null;
  rag_composite_hm?: number | null;
}

export interface LeaderboardResponse {
  dataset: string;
  metric: string;
  lower_is_better: boolean;
  rows: LeaderboardRow[];
  selection: Record<string, unknown>;
  significance_vs_bm25: Array<Record<string, unknown>>;
}

export interface QueryListItem {
  dataset: string;
  query_id: string;
  text_redistributable: boolean;
  query_text: string | null;
  query_label: string;
  n_gold: number;
  primary_failure: string;
  failures_by_pipeline: Record<string, string>;
  pipeline_summary: Record<
    string,
    {
      'ndcg@10': number;
      best_gold_rank: number | null;
      'gold_hits@10': number;
      failure_category: string;
    }
  >;
  has_qa_sample: boolean;
}

export interface QueryDetail {
  dataset: string;
  query_id: string;
  text_redistributable: boolean;
  query_text: string | null;
  query_label: string;
  gold_doc_ids: string[];
  n_gold: number;
  answers: string[];
  primary_failure: string;
  failures_by_pipeline: Record<string, string>;
  pipelines: Record<
    string,
    {
      'ndcg@10': number;
      best_gold_rank: number | null;
      'gold_hits@10': number;
      failure_category: string;
      top10: Array<{
        doc_id: string;
        rank: number;
        score: number;
        is_gold: boolean;
        relevance: number;
        n_tokens: number;
        title: string;
        snippet: string | null;
        matched_terms: string[];
      }>;
    }
  >;
  rank_flow: Array<{
    doc_id: string;
    is_gold: boolean;
    bm25_rank: number | null;
    dense_rank: number | null;
    fused_rank: number | null;
    rerank_rank: number | null;
  }>;
  qa_sample?: Record<string, unknown>;
}

export interface RouterPredictResponse {
  query: string;
  recommended_strategy: string;
  recommended_label: string;
  recommended_family: StrategyFamily;
  predicted_ndcg10: Record<string, number>;
  utility_scores: Record<string, number>;
  expected_latency_ms: number;
  latency_penalty: number;
  features: Record<string, number>;
  inference_ms: number;
}

export const api = {
  health: () => fetchJson<HealthData>('/health'),
  overview: () => fetchJson<OverviewData>('/overview'),
  datasets: () => fetchJson<{ datasets: Array<Record<string, unknown>> }>('/datasets'),
  pipelines: () => fetchJson<{ pipelines: Array<Record<string, unknown>> }>('/pipelines'),
  leaderboard: (dataset: string, metric: string) =>
    fetchJson<LeaderboardResponse>(
      `/leaderboard?dataset=${encodeURIComponent(dataset)}&metric=${encodeURIComponent(metric)}`,
    ),
  queries: (
    dataset: string,
    params: { page?: number; page_size?: number; failure?: string; search?: string; pipeline?: string },
  ) => {
    const qs = new URLSearchParams();
    if (params.page) qs.set('page', String(params.page));
    if (params.page_size) qs.set('page_size', String(params.page_size));
    if (params.failure && params.failure !== 'all') qs.set('failure', params.failure);
    if (params.search) qs.set('search', params.search);
    if (params.pipeline) qs.set('pipeline', params.pipeline);
    return fetchJson<{
      dataset: string;
      total: number;
      page: number;
      page_size: number;
      total_pages: number;
      text_redistributable: boolean;
      local_hydrated: boolean;
      items: QueryListItem[];
    }>(`/queries/${encodeURIComponent(dataset)}?${qs.toString()}`);
  },
  queryDetail: (dataset: string, queryId: string) =>
    fetchJson<QueryDetail>(`/queries/${encodeURIComponent(dataset)}/${encodeURIComponent(queryId)}`),
  chunkingSummary: () =>
    fetchJson<{ results: Array<Record<string, unknown>>; preview_docs: Array<Record<string, unknown>> }>(
      '/chunking',
    ),
  chunkingDoc: (dataset: string, docId: string) =>
    fetchJson<Record<string, unknown>>(
      `/chunking/${encodeURIComponent(dataset)}/${encodeURIComponent(docId)}`,
    ),
  tradeoffs: () => fetchJson<Record<string, unknown>>('/tradeoffs'),
  importance: () => fetchJson<Record<string, unknown>>('/importance'),
  router: () => fetchJson<Record<string, unknown>>('/router'),
  routerPredict: (query: string, latency_penalty: number) =>
    fetchJson<RouterPredictResponse>('/router/predict', {
      method: 'POST',
      body: JSON.stringify({ query, latency_penalty }),
    }),
  failures: () => fetchJson<Record<string, unknown>>('/failures'),
  judges: () => fetchJson<Record<string, unknown>>('/judges'),
  generation: () => fetchJson<Record<string, unknown>>('/generation'),
  metricsInfo: () => fetchJson<Record<string, unknown>>('/metrics-info'),
  liveRetrieve: (body: { dataset: string; query: string; strategy: string; top_k?: number }) =>
    fetchJson<Record<string, unknown>>('/live/retrieve', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  story: () => fetchJson<Record<string, unknown>>('/story'),
  landscape: () => fetchJson<Record<string, unknown>>('/landscape'),
  constellation: () => fetchJson<Record<string, unknown>>('/constellation'),
  railGrid: () => fetchJson<Record<string, unknown>>('/rail-grid'),
  rankFlow: (dataset: string, queryId: string) =>
    fetchJson<Record<string, unknown>>(
      `/rank-flow/${encodeURIComponent(dataset)}/${encodeURIComponent(queryId)}`,
    ),
  queryLatency: (dataset: string, queryId: string) =>
    fetchJson<Record<string, unknown>>(
      `/latency/${encodeURIComponent(dataset)}/${encodeURIComponent(queryId)}`,
    ),
};

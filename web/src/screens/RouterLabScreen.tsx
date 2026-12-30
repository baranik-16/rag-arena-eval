import React, { useMemo, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Compass, Sparkles } from 'lucide-react';
import { api, type RouterPredictResponse, type StrategyFamily } from '../lib/api';
import { STRATEGY_META } from '../lib/strategyMeta';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon } from '../components/ui/Icon';
import { ProgressButton, RubberSlider } from '../components/ui/InteractivePrimitives';
import { MaskReveal } from '../components/ui/MaskReveal';
import { Card, Input, PillGroup, Skeleton, StrategyChip } from '../components/ui/Primitives';

const SAMPLE_QUERIES = [
  'Which film director won the Academy Award for a movie filmed in New Zealand?',
  'How do transformer attention heads localize syntax in long scientific papers?',
  'What is the difference between a Roth IRA and a traditional 401k contribution limit?',
  'Does vitamin D supplementation reduce upper respiratory tract infection risk?',
];

const STRAT_FAMILY: Record<string, StrategyFamily> = {
  bm25_default: 'lexical',
  dense_bge_small: 'dense',
  hybrid_zscore_bge: 'hybrid',
  hybrid_rrf_bge_rerank: 'reranked',
};

export const RouterLabScreen: React.FC = () => {
  const [queryText, setQueryText] = useState(SAMPLE_QUERIES[0]);
  const [penalty, setPenalty] = useState(0.015);
  const [umapMode, setUmapMode] = useState<'oracle_strategy' | 'routed_strategy'>('oracle_strategy');

  const { data: routerData, isLoading } = useQuery({
    queryKey: ['router'],
    queryFn: api.router,
  });

  const predictMutation = useMutation({
    mutationFn: () => api.routerPredict(queryText, penalty),
  });

  const prediction = predictMutation.data as RouterPredictResponse | undefined;

  const umapPoints = useMemo(() => {
    const raw = (routerData?.umap_points as Array<Record<string, unknown>> | undefined) ?? [];
    // Subsample evenly to ~450 points for silky 60fps SVG scatter rendering
    const step = Math.max(1, Math.floor(raw.length / 450));
    return raw.filter((_, i) => i % step === 0);
  }, [routerData]);

  const topFeatures = useMemo(
    () => ((routerData?.top_features as Array<{ feature: string; importance: number }> | undefined) ?? []).slice(0, 10),
    [routerData],
  );

  const lodoRows = (routerData?.lodo_generalization as Array<Record<string, unknown>> | undefined) ?? [];
  const headline = (routerData?.headline_models as Record<string, Record<string, unknown>> | undefined) ?? {};
  const ridgeBest = headline['ridge_lam0.015'];
  const lgbmBest = headline['lightgbm_lam0.015'];

  if (isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-28 rounded-2xl" />
        <Skeleton className="h-80 rounded-2xl" />
      </div>
    );
  }

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
            Adaptive Per-Query Strategy Selection · 3,643 Pooled Test Queries
          </p>
          <DecodeText
            as="h1"
            text="Learned Query Router Lab"
            durationMs={720}
            className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
          />
          <p className="mt-1 text-sm text-[var(--ink-2)]">
            Predicts expected nDCG@10 per strategy and routes queries subject to a tunable latency penalty.
          </p>
        </div>
      </MaskReveal>

      {/* Headline Router Comparison Strip */}
      {ridgeBest && (
        <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
          <Card>
            <p className="text-xs text-[var(--ink-3)]">Best Single Strategy</p>
            <p className="mt-1 font-mono-code text-2xl font-semibold tabular-nums">0.5179</p>
            <p className="mt-1 text-xs text-[var(--ink-2)]">Hybrid + Rerank · 119.0 ms</p>
          </Card>
          <Card className="border-[var(--strat-routed)]">
            <div className="flex items-center justify-between">
              <p className="text-xs text-[var(--ink-3)]">Ridge Router (λ=0.015)</p>
              <StrategyChip family="routed" />
            </div>
            <p className="mt-1 font-mono-code text-2xl font-semibold tabular-nums text-[var(--ev-found)]">
              {Number(ridgeBest['ndcg@10']).toFixed(4)}
            </p>
            <p className="mt-1 text-xs text-[var(--ink-2)]">
              +{Number(ridgeBest.delta_vs_best_single).toFixed(4)} (p={Number(ridgeBest.p_vs_best_single).toFixed(4)}) ·{' '}
              −{Number(ridgeBest.latency_savings_vs_rerank_pct).toFixed(1)}% lat
            </p>
          </Card>
          <Card>
            <p className="text-xs text-[var(--ink-3)]">LightGBM Router (λ=0.015)</p>
            <p className="mt-1 font-mono-code text-2xl font-semibold tabular-nums">
              {lgbmBest ? Number(lgbmBest['ndcg@10']).toFixed(4) : '0.5162'}
            </p>
            <p className="mt-1 text-xs text-[var(--ink-2)]">
              {lgbmBest ? `${Number(lgbmBest.mean_latency_ms).toFixed(1)} ms (−${Number(lgbmBest.latency_savings_vs_rerank_pct).toFixed(1)}% lat)` : ''}
            </p>
          </Card>
          <Card>
            <p className="text-xs text-[var(--ink-3)]">Per-Query Oracle (Upper Bound)</p>
            <p className="mt-1 font-mono-code text-2xl font-semibold tabular-nums">
              {Number(ridgeBest['oracle_ndcg@10']).toFixed(4)}
            </p>
            <p className="mt-1 text-xs text-[var(--ink-2)]">
              Ridge closes {Number(ridgeBest.oracle_gap_closed_pct).toFixed(1)}% of Oracle gap
            </p>
          </Card>
        </div>
      )}

      {/* Live Interactive Router Box (POST /router/predict) */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Icon icon={Compass} size={20} className="text-[var(--strat-routed)]" />
            <div>
              <h2 className="text-sm font-semibold">Live Query Router Inference</h2>
              <p className="text-xs text-[var(--ink-3)]">
                Powered directly by the committed 248 KB LightGBM artifact (`artifacts/router_model.joblib`).
              </p>
            </div>
          </div>
          <span className="inline-flex items-center gap-1 rounded-full bg-[var(--ev-found-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--ev-found)]">
            <Icon icon={Sparkles} size={16} className="!h-3 !w-3" />
            Works in Demo Pack Mode
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-12">
          <div className="space-y-2 md:col-span-7">
            <label htmlFor="router-query-input" className="text-xs font-medium text-[var(--ink-2)]">
              Enter any question or search query
            </label>
            <Input
              id="router-query-input"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Type a query to predict the optimal retrieval pipeline…"
            />
            <div className="flex flex-wrap gap-1.5 pt-1">
              {SAMPLE_QUERIES.map((sq, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setQueryText(sq)}
                  className="rounded-lg bg-[var(--bg-surface-2)] px-2.5 py-1 text-[11px] text-[var(--ink-2)] hover:bg-[var(--bg-surface-3)] cursor-pointer"
                >
                  Sample #{i + 1}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col justify-between gap-3 md:col-span-5">
            <RubberSlider
              label="Latency Penalty (λ)"
              min={0}
              max={0.08}
              step={0.005}
              value={penalty}
              onChange={setPenalty}
              formatValue={(v) => `λ=${v.toFixed(3)}`}
            />
            <ProgressButton
              label="Predict best strategy"
              runningLabel="Scoring"
              doneLabel="Routed"
              status={predictMutation.isPending ? 'running' : prediction ? 'done' : 'idle'}
              progress={predictMutation.isPending ? 0.65 : 1}
              onClick={() => predictMutation.mutate()}
              data-testid="router-predict-btn"
            />
          </div>
        </div>

        {prediction && (
          <MaskReveal>
            <div className="rounded-2xl bg-[var(--bg-surface-2)] p-4 alpha-border">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <span className="text-xs text-[var(--ink-3)]">Recommended Strategy</span>
                  <div className="mt-1 flex items-center gap-2">
                    <span className="text-base font-semibold text-[var(--ink-1)]">
                      {prediction.recommended_label}
                    </span>
                    <StrategyChip family={prediction.recommended_family} />
                  </div>
                </div>
                <div className="text-right font-mono-code text-xs tabular-nums text-[var(--ink-2)]">
                  <div>Est. Latency: {prediction.expected_latency_ms} ms</div>
                  <div>Router overhead: {prediction.inference_ms} ms</div>
                </div>
              </div>

              <div className="mt-4 grid gap-2 sm:grid-cols-4">
                {Object.entries(prediction.predicted_ndcg10).map(([strat, predVal]) => {
                  const isWin = strat === prediction.recommended_strategy;
                  return (
                    <div
                      key={strat}
                      className={`rounded-xl p-2.5 text-xs ${
                        isWin
                          ? 'bg-[var(--ev-found-bg)] border border-[var(--ev-found-border)]'
                          : 'bg-[var(--bg-surface)] alpha-border-subtle'
                      }`}
                    >
                      <StrategyChip family={STRAT_FAMILY[strat] || 'hybrid'} label={strat.replace(/_/g, ' ')} />
                      <div className="mt-2 font-mono-code tabular-nums">
                        <div className="font-semibold text-[var(--ink-1)]">Pred nDCG: {predVal.toFixed(4)}</div>
                        <div className="text-[11px] text-[var(--ink-3)]">
                          Utility: {prediction.utility_scores[strat]?.toFixed(4)}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </MaskReveal>
        )}
      </Card>

      {/* UMAP Query Projection + Feature Importances */}
      <div className="grid gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-7 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold">2D UMAP of Test Queries by Winning Strategy</h2>
              <p className="text-xs text-[var(--ink-3)]">
                BGE query embeddings projected into 2D; hover points to inspect query regime.
              </p>
            </div>
            <PillGroup
              layoutId="umap-color-mode"
              ariaLabel="UMAP color mode"
              value={umapMode}
              onChange={setUmapMode}
              options={[
                { value: 'oracle_strategy', label: 'Oracle Winner' },
                { value: 'routed_strategy', label: 'Routed Choice' },
              ]}
            />
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis type="number" dataKey="x" hide />
                <YAxis type="number" dataKey="y" hide />
                <Tooltip
                  content={({ payload }) => {
                    const pt = payload?.[0]?.payload as Record<string, unknown> | undefined;
                    if (!pt) return null;
                    return (
                      <div className="max-w-xs rounded-xl bg-[var(--bg-elevated)] p-2.5 text-xs alpha-border-strong shadow-[var(--shadow-md)]">
                        <p className="font-semibold uppercase text-[var(--ink-3)]">{String(pt.dataset)}</p>
                        <p className="mt-1 line-clamp-2 text-[var(--ink-1)]">{String(pt.query_preview)}</p>
                        <p className="mt-1 font-mono-code text-[11px] text-[var(--ink-2)]">
                          Oracle: {String(pt.oracle_strategy)} · Routed: {String(pt.routed_strategy)}
                        </p>
                      </div>
                    );
                  }}
                />
                <Scatter data={umapPoints}>
                  {umapPoints.map((pt, i) => {
                    const strat = String(pt[umapMode] ?? 'hybrid_zscore_bge');
                    const fam = STRAT_FAMILY[strat] || 'hybrid';
                    return <Cell key={i} fill={STRATEGY_META[fam].colorVar} fillOpacity={0.78} />;
                  })}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="lg:col-span-5 space-y-3">
          <h2 className="text-sm font-semibold">Top Router Feature Importances</h2>
          <p className="text-xs text-[var(--ink-3)]">
            Cheap stage-1 score dispersion & BM25/Dense Jaccard overlap outrank text-only cues.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topFeatures} layout="vertical" margin={{ top: 4, right: 16, left: 28, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis type="number" tick={{ fontSize: 10, fill: 'var(--ink-3)' }} />
                <YAxis type="category" dataKey="feature" width={118} tick={{ fontSize: 10, fill: 'var(--ink-1)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-default)',
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="importance" name="Importance" fill="var(--strat-routed)" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Honest Leave-One-Dataset-Out Generalization Table */}
      <Card>
        <h2 className="text-sm font-semibold">Leave-One-Dataset-Out (LODO) Zero-Shot Generalization</h2>
        <p className="mt-1 text-xs text-[var(--ink-2)]">
          Honest negative finding: a router trained on 4 short-passage datasets tracks near parity on unseen short-passage
          sets at 35–50% lower latency, but drops −0.0477 on held-out Qasper because short-passage training cannot teach
          long-document 512-token dense truncation.
        </p>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[var(--ink-3)]">
                <th className="py-2 pr-4">Held-Out Dataset</th>
                <th className="py-2 pr-4">Best Single</th>
                <th className="py-2 pr-4">LODO Router</th>
                <th className="py-2 pr-4">Delta</th>
                <th className="py-2 pr-4">Oracle</th>
                <th className="py-2">Mean Latency</th>
              </tr>
            </thead>
            <tbody>
              {lodoRows.map((r) => {
                const delta = Number(r.delta_vs_best_single);
                return (
                  <tr key={String(r.held_out_dataset)} className="border-b border-[var(--border-subtle)]">
                    <td className="py-2.5 pr-4 font-semibold uppercase text-[var(--ink-1)]">
                      {String(r.held_out_dataset)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono-code">
                      {Number(r['best_single_ndcg@10']).toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono-code">
                      {Number(r['lodo_router_ndcg@10']).toFixed(4)}
                    </td>
                    <td
                      className="py-2.5 pr-4 font-mono-code font-medium"
                      style={{ color: delta >= -0.01 ? 'var(--ev-found)' : 'var(--ev-missed)' }}
                    >
                      {delta >= 0 ? '+' : ''}
                      {delta.toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono-code text-[var(--ink-3)]">
                      {Number(r['oracle_ndcg@10']).toFixed(4)}
                    </td>
                    <td className="py-2.5 font-mono-code">{Number(r.mean_latency_ms).toFixed(1)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
};

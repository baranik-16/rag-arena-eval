import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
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
import { api, type LeaderboardRow } from '../lib/api';
import { STRATEGY_META } from '../lib/strategyMeta';
import { DecodeText } from '../components/ui/DecodeText';
import { MaskReveal } from '../components/ui/MaskReveal';
import { Card, PillGroup, Skeleton, StrategyChip } from '../components/ui/Primitives';

type XAxisKey = 'latency_p95_ms' | 'cost_usd_per_10k';
type YAxisKey = 'ndcg@10' | 'recall@10' | 'mrr@10';
type AblationTab = 'faiss' | 'rerank' | 'finetune';

export const TradeoffsScreen: React.FC = () => {
  const [xAxis, setXAxis] = useState<XAxisKey>('latency_p95_ms');
  const [yAxis, setYAxis] = useState<YAxisKey>('ndcg@10');
  const [ablation, setAblation] = useState<AblationTab>('faiss');

  const { data: tradeoffs, isLoading } = useQuery({
    queryKey: ['tradeoffs'],
    queryFn: api.tradeoffs,
  });
  const { data: importance } = useQuery({
    queryKey: ['importance'],
    queryFn: api.importance,
  });

  const points = useMemo(
    () => ((tradeoffs?.pareto_points as LeaderboardRow[] | undefined) ?? []),
    [tradeoffs],
  );

  const anovaRows = useMemo(() => {
    const raw = (importance?.main_grid_anova as Array<Record<string, unknown>> | undefined) ?? [];
    return raw
      .filter((r) => String(r.factor) !== 'dataset' && String(r.factor) !== 'residual')
      .map((r) => ({
        factor: String(r.factor),
        pct: Number((Number(r.within_dataset_eta_sq ?? r.eta_sq ?? 0) * 100).toFixed(1)),
        p: Number(r.p_value ?? 1),
      }));
  }, [importance]);

  if (isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-24 rounded-2xl" />
        <Skeleton className="h-96 rounded-2xl" />
      </div>
    );
  }

  const faissRows = ((tradeoffs?.faiss_ablation as Record<string, unknown>)?.results as Array<Record<string, unknown>>) ?? [];
  const rerankRows = ((tradeoffs?.rerank_depth_ablation as Record<string, unknown>)?.rows as Array<Record<string, unknown>>) ?? [];
  const ftCollapse = (tradeoffs?.finetune_bm25_neg_ablation as Array<Record<string, unknown>>) ?? [];
  const ftSummary = (tradeoffs?.finetune_summary as Array<Record<string, unknown>>) ?? [];

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
            Quality · Latency · Cost · ANOVA Importance
          </p>
          <DecodeText
            as="h1"
            text="Trade-Offs & Design Knobs"
            durationMs={720}
            className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
          />
          <p className="mt-1 text-sm text-[var(--ink-2)]">
            Pareto frontier across 20 pipelines, Type-II ANOVA configuration importance, and key ablations.
          </p>
        </div>
      </MaskReveal>

      {/* Pareto Frontier + Config Importance */}
      <div className="grid gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-7 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold">Pareto Frontier (Macro 5-Dataset Average)</h2>
              <p className="text-xs text-[var(--ink-3)]">
                Ringed dots are Pareto-optimal. Hybrid Z-Score dominates RRF & Reranking at 58 ms.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <PillGroup
                layoutId="pareto-x"
                ariaLabel="X axis"
                value={xAxis}
                onChange={setXAxis}
                options={[
                  { value: 'latency_p95_ms', label: 'Latency (ms)' },
                  { value: 'cost_usd_per_10k', label: 'Cost ($/10k)' },
                ]}
              />
              <PillGroup
                layoutId="pareto-y"
                ariaLabel="Y axis"
                value={yAxis}
                onChange={setYAxis}
                options={[
                  { value: 'ndcg@10', label: 'nDCG@10' },
                  { value: 'recall@10', label: 'Recall@10' },
                  { value: 'mrr@10', label: 'MRR@10' },
                ]}
              />
            </div>
          </div>

          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 16, left: 4, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis
                  type="number"
                  dataKey={xAxis}
                  name={xAxis === 'latency_p95_ms' ? 'Latency p95 (ms)' : 'Cost USD / 10k'}
                  tick={{ fontSize: 11, fill: 'var(--ink-3)' }}
                />
                <YAxis
                  type="number"
                  dataKey={yAxis}
                  domain={['auto', 'auto']}
                  tick={{ fontSize: 11, fill: 'var(--ink-3)' }}
                />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  content={({ payload }) => {
                    const p = payload?.[0]?.payload as LeaderboardRow | undefined;
                    if (!p) return null;
                    return (
                      <div className="rounded-xl bg-[var(--bg-elevated)] p-3 text-xs alpha-border-strong shadow-[var(--shadow-md)]">
                        <p className="font-semibold text-[var(--ink-1)]">{p.display_name}</p>
                        <div className="mt-1">
                          <StrategyChip family={p.family} />
                        </div>
                        <div className="mt-2 space-y-0.5 font-mono-code tabular-nums text-[var(--ink-2)]">
                          <div>nDCG@10: {p['ndcg@10'].toFixed(4)}</div>
                          <div>Latency p95: {p.latency_p95_ms.toFixed(1)} ms</div>
                          <div>Cost / 10k: ${p.cost_usd_per_10k.toFixed(4)}</div>
                        </div>
                      </div>
                    );
                  }}
                />
                <Scatter data={points} name="Pipelines">
                  {points.map((pt) => {
                    const meta = STRATEGY_META[pt.family] || STRATEGY_META.hybrid;
                    return (
                      <Cell
                        key={pt.pipeline}
                        fill={meta.colorVar}
                        stroke={pt.is_pareto ? 'var(--ink-1)' : 'transparent'}
                        strokeWidth={pt.is_pareto ? 2.5 : 0}
                      />
                    );
                  })}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* Configuration Importance (Type-II ANOVA) */}
        <Card className="lg:col-span-5 flex flex-col justify-between space-y-4">
          <div>
            <h2 className="text-sm font-semibold">Which Design Knob Matters Most?</h2>
            <p className="mt-1 text-xs text-[var(--ink-3)]">
              Type-II ANOVA within-dataset variance explained across the factorial grid.
            </p>
            <div className="mt-4 h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={anovaRows} layout="vertical" margin={{ top: 6, right: 20, left: 20, bottom: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                  <XAxis type="number" unit="%" tick={{ fontSize: 11, fill: 'var(--ink-3)' }} />
                  <YAxis type="category" dataKey="factor" tick={{ fontSize: 12, fill: 'var(--ink-1)' }} width={80} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'var(--bg-elevated)',
                      border: '1px solid var(--border-default)',
                      borderRadius: 12,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="pct" name="Within-dataset η² (%)" fill="var(--accent)" radius={[0, 8, 8, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl bg-[var(--bg-surface-2)] p-3.5 text-xs leading-relaxed text-[var(--ink-2)] alpha-border-subtle">
            <strong className="text-[var(--ink-1)]">Key insight:</strong> Retriever choice explains{' '}
            <strong className="tabular-nums text-[var(--ink-1)]">15.9%</strong> of within-dataset variance — more
            than fusion (<strong className="tabular-nums">9.3%</strong>) and reranking (
            <strong className="tabular-nums">6.1%</strong>). The remaining ~68% comes from{' '}
            <em>dataset × retriever interaction</em>, motivating per-query routing.
          </div>
        </Card>
      </div>

      {/* Ablation Explorer */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold">Ablation Explorer</h2>
            <p className="text-xs text-[var(--ink-3)]">
              Inspect controlled engineering ablations (FAISS HNSW, rerank depth, fine-tuning negative mining).
            </p>
          </div>
          <PillGroup
            layoutId="ablation-tab"
            ariaLabel="Select ablation"
            value={ablation}
            onChange={setAblation}
            options={[
              { value: 'faiss', label: 'FAISS HNSW vs Exact' },
              { value: 'rerank', label: 'Rerank Depth (M)' },
              { value: 'finetune', label: 'Fine-Tuning & Neg Mining' },
            ]}
          />
        </div>

        {ablation === 'faiss' && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--ink-3)]">
                  <th className="py-2 pr-4">Index Mode (FiQA 57.6k docs)</th>
                  <th className="py-2 pr-4">nDCG@10</th>
                  <th className="py-2 pr-4">Recall@10</th>
                  <th className="py-2 pr-4">Search Latency (ms)</th>
                  <th className="py-2">Speedup</th>
                </tr>
              </thead>
              <tbody>
                {faissRows.map((r, i) => (
                  <tr key={i} className="border-b border-[var(--border-subtle)]">
                    <td className="py-2.5 pr-4 font-medium text-[var(--ink-1)]">{String(r.method ?? r.index)}</td>
                    <td className="py-2.5 pr-4 font-mono-code">{Number(r['ndcg@10']).toFixed(4)}</td>
                    <td className="py-2.5 pr-4 font-mono-code">{Number(r['recall@10']).toFixed(4)}</td>
                    <td className="py-2.5 pr-4 font-mono-code">{Number(r.latency_ms ?? r.mean_latency_ms).toFixed(2)} ms</td>
                    <td className="py-2.5 font-mono-code text-[var(--ev-found)]">
                      {r.speedup ? `${Number(r.speedup).toFixed(1)}×` : '1.0×'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {ablation === 'rerank' && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--ink-3)]">
                  <th className="py-2 pr-4">Dataset</th>
                  <th className="py-2 pr-4">Depth M</th>
                  <th className="py-2 pr-4">nDCG@10</th>
                  <th className="py-2 pr-4">Recall@10</th>
                  <th className="py-2">Rerank Latency p95</th>
                </tr>
              </thead>
              <tbody>
                {rerankRows.slice(0, 15).map((r, i) => (
                  <tr key={i} className="border-b border-[var(--border-subtle)]">
                    <td className="py-2 pr-4 font-medium uppercase text-[var(--ink-1)]">{String(r.dataset)}</td>
                    <td className="py-2 pr-4 font-mono-code">M={String(r.rerank_depth ?? r.depth)}</td>
                    <td className="py-2 pr-4 font-mono-code">{Number(r['ndcg@10']).toFixed(4)}</td>
                    <td className="py-2 pr-4 font-mono-code">{Number(r['recall@10']).toFixed(4)}</td>
                    <td className="py-2 font-mono-code">{Number(r.latency_p95_ms ?? r.rerank_latency_ms ?? 0).toFixed(1)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {ablation === 'finetune' && (
          <div className="space-y-4">
            <div className="rounded-xl bg-[var(--ev-missed-bg)] p-3.5 text-xs text-[var(--ink-1)] border border-[var(--ev-missed-border)]">
              <strong>Negative-Mining Lesson:</strong> Training the cross-encoder with BM25-only hard negatives + BCE
              collapsed FiQA nDCG@10 from <code className="font-mono-code">0.3901 → 0.2016</code> via lexical-overlap shortcut bias.
              Switching to dense-mined hard negatives (top-5 skipped) + listwise InfoNCE lifted FiQA to{' '}
              <code className="font-mono-code">0.4002 ± 0.0035</code> AND improved cross-domain HotpotQA to{' '}
              <code className="font-mono-code">0.8534</code> (3 seeds).
            </div>
            <div className="grid gap-3 md:grid-cols-2">
              {ftSummary.slice(0, 8).map((r, i) => (
                <div key={i} className="rounded-xl bg-[var(--bg-surface-2)] p-3 text-xs alpha-border-subtle">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-[var(--ink-1)]">
                      {String(r.model)} · {String(r.dataset).toUpperCase()}
                    </span>
                    <span className="font-mono-code tabular-nums text-[var(--ink-1)]">
                      {Number(r['ndcg@10_mean']).toFixed(4)} ± {Number(r['ndcg@10_std'] ?? 0).toFixed(4)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
            {ftCollapse.length > 0 && (
              <p className="text-[11px] text-[var(--ink-3)]">
                Archived BM25-negative collapse records: {ftCollapse.length} dataset evaluations preserved in results/finetune_bm25_neg_ablation.csv.
              </p>
            )}
          </div>
        )}
      </Card>
    </div>
  );
};

import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api, type StrategyFamily } from '../lib/api';
import { useCrossfilterStore } from '../store/useCrossfilterStore';
import { QualityLandscape, type LandscapePoint, type LandscapeSurface } from '../components/schematic/QualityLandscape';
import {
  Button,
  FigureFrame,
  SegmentedControl,
  Sidenote,
  Skeleton,
  StrategyGlyph,
} from '../components/schematic/SchematicPrimitives';
import { Scrub } from '../components/schematic/Scrub';

const FAMILIES: StrategyFamily[] = ['lexical', 'dense', 'hybrid', 'reranked'];

export const TradeoffsScreen: React.FC = () => {
  const [ablation, setAblation] = useState<'faiss' | 'rerank' | 'finetune'>('faiss');
  const [latencyBudget, setLatencyBudget] = useState(150);

  const families = useCrossfilterStore((s) => s.families);
  const toggleFamily = useCrossfilterStore((s) => s.toggleFamily);
  const setLatencyRange = useCrossfilterStore((s) => s.setLatencyRange);

  const { data: landscapeRaw, isLoading } = useQuery({ queryKey: ['landscape'], queryFn: api.landscape });
  const { data: tradeoffs } = useQuery({ queryKey: ['tradeoffs'], queryFn: api.tradeoffs });
  const { data: importance } = useQuery({ queryKey: ['importance'], queryFn: api.importance });

  const macroLand = useMemo(() => {
    const tm = landscapeRaw?.tradeoffs_macro as
      | {
          evaluated_points: Array<Record<string, unknown>>;
          pareto_ridge: Array<Record<string, unknown>>;
          surface: LandscapeSurface;
        }
      | undefined;
    if (!tm) return null;

    const filtered = tm.evaluated_points.filter((p) => {
      if (Number(p.latency_p95_ms) > latencyBudget) return false;
      if (families.length > 0 && !families.includes(p.family as StrategyFamily)) return false;
      return true;
    });

    const toPt = (p: Record<string, unknown>): LandscapePoint => ({
      id: String(p.pipeline),
      label: String(p.pipeline),
      x: Number(p.latency_p95_ms),
      y: Number(p['recall@10']),
      z: Number(p['ndcg@10']),
      isPareto: Boolean(p.is_pareto),
      meta: `$${Number(p.cost_usd_per_10k).toFixed(4)}/10k`,
    });

    return {
      points: filtered.map(toPt),
      ridge: tm.pareto_ridge.filter((p) => Number(p.latency_p95_ms) <= latencyBudget).map(toPt),
      surface: tm.surface,
    };
  }, [landscapeRaw, latencyBudget, families]);

  const factors = ((importance?.main_grid_anova as { factors?: Array<Record<string, unknown>> })?.factors) ?? [];
  const faissRows = ((tradeoffs?.faiss_ablation as Record<string, unknown>)?.comparisons as Array<Record<string, unknown>>) ?? [];
  const rerankRows = Array.isArray(tradeoffs?.rerank_depth_ablation)
    ? (tradeoffs.rerank_depth_ablation as Array<Record<string, unknown>>)
    : [];
  const ftSummary = (tradeoffs?.finetune_summary as Array<Record<string, unknown>>) ?? [];

  if (isLoading) return <Skeleton className="h-96 w-full" />;

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Trade-Offs · Quality Landscape (F4) · Global Crossfilter (F13) · Type-II ANOVA
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">
          Quality Landscape & Design Knobs
        </h1>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-3 text-xs">
          <div>
            Constrain p95 latency budget to{' '}
            <Scrub
              label="p95 Latency budget ms"
              value={latencyBudget}
              onChange={(v) => {
                setLatencyBudget(v);
                setLatencyRange(v < 150 ? [0, v] : null, 'tradeoffs');
              }}
              min={15}
              max={150}
              step={5}
              snapToGrid={false}
              unit="ms"
            />{' '}
            — synchronizes globally with the Arena leaderboard via Crossfilter.
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {FAMILIES.map((f) => {
              const active = families.includes(f);
              return (
                <button
                  key={f}
                  type="button"
                  onClick={() => toggleFamily(f, 'tradeoffs')}
                  className={`cursor-pointer ${active ? 'outline outline-2 outline-[var(--ink-1)]' : 'opacity-80 hover:opacity-100'}`}
                >
                  <StrategyGlyph family={f} />
                </button>
              );
            })}
            {families.length > 0 && (
              <Button size="sm" variant="ghost" onClick={() => useCrossfilterStore.getState().clearAll()}>
                Reset
              </Button>
            )}
          </div>
        </div>
      </header>

      {/* Fig 5.1 — Quality Landscape (d3-contour) */}
      {macroLand && (
        <FigureFrame
          figNumber="FIG. 5.1"
          title="Macro Quality Landscape — Latency × Recall@10 → nDCG@10 (F4)"
          caption="Solid dots show the 20 evaluated macro pipelines; dashed isolines show IDW-interpolated nDCG@10 ('estimated'); solid green ridge connects Pareto-optimal configurations."
          sidenote={
            <Sidenote index="1" title="Pareto Winner">
              hybrid_zscore_bge sits on the Pareto ridge at 57.9 ms p95 and 0.5293 macro nDCG@10, dominating both RRF and MS-MARCO reranking.
            </Sidenote>
          }
        >
          <QualityLandscape
            title="Macro latency vs recall quality landscape"
            xLabel="p95 Latency (ms)"
            yLabel="Macro Recall@10"
            zLabel="Macro nDCG@10"
            surface={macroLand.surface}
            points={macroLand.points}
            paretoRidge={macroLand.ridge}
            formatX={(v) => `${v.toFixed(0)}ms`}
            formatY={(v) => v.toFixed(2)}
          />
        </FigureFrame>
      )}

      {/* Fig 5.2 — Type-II ANOVA Configuration Importance */}
      <FigureFrame
        figNumber="FIG. 5.2"
        title="Configuration Importance (Type-II ANOVA Within-Dataset η²)"
        caption="Proportion of within-dataset nDCG@10 variance explained by each design knob across the 85-configuration factorial grid."
        sidenote={
          <Sidenote index="2" title="Interaction">
            68.8% of within-dataset variance stems from dataset × retriever interaction, motivating the learned query router.
          </Sidenote>
        }
      >
        <div className="space-y-3">
          {factors.map((f) => {
            const pct = Number(f.eta_sq_within_dataset ?? 0) * 100;
            return (
              <div key={String(f.knob)} className="space-y-1 font-mono-tech text-xs">
                <div className="flex justify-between">
                  <span className="font-semibold uppercase text-[var(--ink-1)]">{String(f.knob)}</span>
                  <span>
                    {pct.toFixed(1)}% · F={Number(f.f_stat).toFixed(2)} · p={Number(f.p_value).toFixed(4)}
                  </span>
                </div>
                <div className="h-4 w-full border border-[var(--rule)] bg-[var(--bg-well)]">
                  <div className="h-full bg-[var(--pen-hybrid)]" style={{ width: `${Math.min(100, pct * 4)}%` }} />
                </div>
              </div>
            );
          })}
        </div>
      </FigureFrame>

      {/* Fig 5.3 — Controlled Ablations */}
      <FigureFrame
        figNumber="FIG. 5.3"
        title="Controlled Engineering Ablations"
        caption="Exact search vs FAISS HNSW, cross-encoder rerank depth M, and 3-seed fine-tuning with negative-mining ablation."
        actions={
          <SegmentedControl
            ariaLabel="Ablation study"
            value={ablation}
            onChange={setAblation}
            options={[
              { value: 'faiss', label: 'FAISS HNSW' },
              { value: 'rerank', label: 'Rerank Depth (M)' },
              { value: 'finetune', label: 'Fine-Tuning & Neg Mining' },
            ]}
          />
        }
      >
        {ablation === 'faiss' && (
          <table className="w-full border-collapse text-left font-mono-tech text-xs">
            <thead>
              <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                <th className="py-1.5 pr-3">Index (FiQA 57.6k docs)</th>
                <th className="py-1.5 pr-3">nDCG@10</th>
                <th className="py-1.5 pr-3">Recall@10</th>
                <th className="py-1.5">Search Latency</th>
              </tr>
            </thead>
            <tbody>
              {faissRows.map((r, i) => (
                <tr key={i} className="border-b border-[var(--rule)]">
                  <td className="py-1.5 pr-3 font-medium">{String(r.method ?? r.index)}</td>
                  <td className="py-1.5 pr-3">{Number(r['ndcg@10']).toFixed(4)}</td>
                  <td className="py-1.5 pr-3">{Number(r['recall@10']).toFixed(4)}</td>
                  <td className="py-1.5">{Number(r.latency_ms ?? r.mean_latency_ms ?? 0).toFixed(2)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {ablation === 'rerank' && (
          <table className="w-full border-collapse text-left font-mono-tech text-xs">
            <thead>
              <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                <th className="py-1.5 pr-3">Dataset</th>
                <th className="py-1.5 pr-3">Depth M</th>
                <th className="py-1.5 pr-3">nDCG@10</th>
                <th className="py-1.5">p95 Latency</th>
              </tr>
            </thead>
            <tbody>
              {rerankRows.map((r, i) => (
                <tr key={i} className="border-b border-[var(--rule)]">
                  <td className="py-1.5 pr-3 uppercase font-semibold">{String(r.dataset)}</td>
                  <td className="py-1.5 pr-3">M={String(r.rerank_depth)}</td>
                  <td className="py-1.5 pr-3">{Number(r['ndcg@10']).toFixed(4)}</td>
                  <td className="py-1.5">{Number(r.latency_p95_ms ?? 0).toFixed(1)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {ablation === 'finetune' && (
          <div className="space-y-3 text-xs">
            <div className="hatch-lost border border-[var(--signal-lost)] p-3 font-mono-tech">
              <strong>Negative-Mining Failure Mode:</strong> BM25-only hard negatives with BCE collapsed FiQA CE nDCG@10
              from 0.3901 to 0.2016. Dense-mined hard negatives (top-5 skipped) + listwise InfoNCE lifted FiQA to 0.4002
              and HotpotQA to 0.8534 across 3 seeds.
            </div>
            <div className="grid gap-2 md:grid-cols-2">
              {ftSummary.slice(0, 8).map((r, i) => (
                <div key={i} className="flex justify-between border border-[var(--rule)] bg-[var(--bg-well)] p-2 font-mono-tech">
                  <span>{String(r.component)} · {String(r.variant)} · {String(r.dataset).toUpperCase()}</span>
                  <strong>{Number(r['ndcg@10']).toFixed(4)}</strong>
                </div>
              ))}
            </div>
          </div>
        )}
      </FigureFrame>
    </div>
  );
};

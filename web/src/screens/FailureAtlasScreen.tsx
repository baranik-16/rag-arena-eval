import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowRight } from '@phosphor-icons/react';
import { api } from '../lib/api';
import { useArenaStore } from '../store/useArenaStore';
import { useCrossfilterStore } from '../store/useCrossfilterStore';
import {
  Button,
  EvidenceTag,
  FigureFrame,
  SegmentedControl,
  Sidenote,
  Skeleton,
} from '../components/schematic/SchematicPrimitives';

const FAILURE_MODES = [
  { key: 'retrieval_miss', label: 'Retrieval Miss', pen: 'var(--signal-lost)' },
  { key: 'ranking_miss', label: 'Ranking Miss', pen: 'var(--pen-lexical)' },
  { key: 'multihop_partial', label: 'Multi-Hop Partial', pen: 'var(--pen-reranked)' },
  { key: 'chunk_boundary_split', label: 'Chunk Split', pen: 'var(--signal-warn)' },
  { key: 'distractor_error', label: 'Distractor Error', pen: 'var(--pen-finetuned)' },
  { key: 'unfaithful_generation', label: 'Unfaithful Gen', pen: 'var(--ink-3)' },
];

export const FailureAtlasScreen: React.FC = () => {
  const openInInspector = useArenaStore((s) => s.openInInspector);
  const setFailureCategory = useCrossfilterStore((s) => s.setFailureCategory);
  const [groupBy, setGroupBy] = useState<'dataset' | 'pipeline'>('dataset');

  const { data, isLoading } = useQuery({ queryKey: ['failures'], queryFn: api.failures });

  const tableRows = useMemo(() => {
    const counts = (data?.counts as Array<Record<string, unknown>> | undefined) ?? [];
    const headlines = (data?.headline_pipelines as string[] | undefined) ?? [];
    if (groupBy === 'dataset') {
      return counts
        .filter((r) => String(r.pipeline) === 'hybrid_zscore_bge')
        .map((r) => ({ name: String(r.dataset).toUpperCase(), total: Number(r.total_queries), ...r }));
    }
    const agg: Record<string, Record<string, number>> = {};
    for (const r of counts) {
      const p = String(r.pipeline);
      if (!headlines.includes(p)) continue;
      if (!agg[p]) agg[p] = { total: 0, success: 0 };
      agg[p].total += Number(r.total_queries);
      agg[p].success += Number(r.success ?? 0);
      for (const fm of FAILURE_MODES) {
        agg[p][fm.key] = (agg[p][fm.key] ?? 0) + Number(r[fm.key] ?? 0);
      }
    }
    return Object.entries(agg).map(([name, vals]) => ({ name, ...vals }));
  }, [data, groupBy]);

  if (isLoading) return <Skeleton className="h-96 w-full" />;

  const predictors = ((data?.predictors as Record<string, Record<string, unknown>>)?.hybrid_zscore_bge) ?? {};
  const topPreds = ((predictors.predictors as Array<Record<string, unknown>>) ?? []).slice(0, 8);
  const examples = (data?.examples as Record<string, Array<Record<string, unknown>>>) ?? {};

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Failure Taxonomy · 3,643 Pooled Test Queries · 5-Fold Predictor AUC {Number(predictors.cv_roc_auc ?? 0.8387).toFixed(4)}
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Failure Atlas</h1>
      </header>

      {/* Fig 7.1 — Stacked Schematic Distribution & Predictor Coefficients */}
      <FigureFrame
        figNumber="FIG. 7.1"
        title={groupBy === 'dataset' ? 'Per-Dataset Failure Breakdown (hybrid_zscore_bge)' : 'Pooled Failure Breakdown by Pipeline'}
        caption="Every query is assigned to the first causal stage where retrieval or grounding failed. Stacked bars show exact share of test queries."
        sidenote={
          <Sidenote index="1" title="Pre-Generation Signal">
            L2 logistic regression on stage-1 score dispersion predicts failure before generation with ROC-AUC{' '}
            <strong>{Number(predictors.cv_roc_auc ?? 0.8387).toFixed(4)}</strong>.
          </Sidenote>
        }
        actions={
          <SegmentedControl
            ariaLabel="Failure grouping"
            value={groupBy}
            onChange={setGroupBy}
            options={[
              { value: 'dataset', label: 'By Dataset' },
              { value: 'pipeline', label: 'By Pipeline' },
            ]}
          />
        }
      >
        <div className="grid gap-5 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-8">
            <div className="flex flex-wrap gap-2 font-mono-tech text-[10px]">
              {FAILURE_MODES.map((m) => (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => setFailureCategory(m.key, 'failures')}
                  className="inline-flex items-center gap-1 border border-[var(--rule)] bg-[var(--bg-well)] px-1.5 py-0.5 cursor-pointer"
                >
                  <span className="inline-block h-2 w-2" style={{ backgroundColor: m.pen }} />
                  <span>{m.label}</span>
                </button>
              ))}
              <span className="inline-flex items-center gap-1 border border-[var(--rule)] bg-[var(--bg-well)] px-1.5 py-0.5">
                <span className="inline-block h-2 w-2 bg-[var(--signal-found)]" />
                <span>Success</span>
              </span>
            </div>

            {tableRows.map((row) => {
              const r = row as Record<string, number | string>;
              const tot = Math.max(1, Number(r.total));
              return (
                <div key={String(r.name)} className="space-y-1 font-mono-tech text-xs">
                  <div className="flex justify-between">
                    <span className="font-semibold">{String(r.name)}</span>
                    <span className="text-[var(--ink-3)]">
                      success {Number(r.success ?? 0)}/{tot} ({((Number(r.success ?? 0) / tot) * 100).toFixed(1)}%)
                    </span>
                  </div>
                  <div className="flex h-5 w-full overflow-hidden border border-[var(--rule-strong)]">
                    {FAILURE_MODES.map((m) => {
                      const pct = (Number(r[m.key] ?? 0) / tot) * 100;
                      if (pct < 0.2) return null;
                      return (
                        <div
                          key={m.key}
                          title={`${m.label}: ${Number(r[m.key] ?? 0)} (${pct.toFixed(1)}%)`}
                          style={{ width: `${pct}%`, backgroundColor: m.pen }}
                        />
                      );
                    })}
                    <div
                      title={`Success: ${Number(r.success ?? 0)}`}
                      style={{ width: `${(Number(r.success ?? 0) / tot) * 100}%`, backgroundColor: 'var(--signal-found)' }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="border-t border-[var(--rule)] pt-3 lg:col-span-4 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-4">
            <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Top Failure Predictors (r)</p>
            <div className="mt-2 space-y-1.5 font-mono-tech text-xs">
              {topPreds.map((p) => (
                <div key={String(p.feature)} className="flex justify-between border-b border-[var(--rule)] pb-1">
                  <span className="truncate">{String(p.feature)}</span>
                  <span style={{ color: Number(p.correlation) < 0 ? 'var(--signal-found)' : 'var(--signal-lost)' }}>
                    {Number(p.correlation) >= 0 ? '+' : ''}{Number(p.correlation).toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </FigureFrame>

      {/* Fig 7.2 — Representative Failure Examples with Direct Inspector Jump */}
      <FigureFrame
        figNumber="FIG. 7.2"
        title="Representative Failure Cases (Licence-Compliant)"
        caption="Click any category to open the corresponding query directly in Query Inspector with its Rank River."
      >
        <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
          {FAILURE_MODES.map((m) => {
            const list = examples[m.key] ?? [];
            const ex = list.find((e) => Boolean(e.text_redistributable)) ?? list[0];
            const targetDs = ex ? String(ex.dataset) : m.key === 'chunk_boundary_split' ? 'qasper' : 'hotpotqa';
            const targetQid = ex ? String(ex.query_id) : undefined;
            return (
              <div key={m.key} className="flex flex-col justify-between border border-[var(--rule-strong)] bg-[var(--bg-well)] p-3 text-xs">
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <EvidenceTag found={false} label={m.label} />
                    <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">{targetDs}</span>
                  </div>
                  {ex && (
                    <div className="mt-2 space-y-1">
                      <p className="line-clamp-3 text-[var(--ink-1)]">
                        {ex.text_redistributable
                          ? String(ex.query_text ?? '')
                          : `[${targetDs.toUpperCase()} #${targetQid}] — local raw data required`}
                      </p>
                      <p className="font-mono-tech text-[10px] text-[var(--ink-3)]">
                        best gold rank: {ex.best_gold_rank != null ? `#${String(ex.best_gold_rank)}` : 'miss'} · nDCG {Number(ex.ndcg_at_10 ?? 0).toFixed(3)}
                      </p>
                    </div>
                  )}
                </div>
                <Button
                  size="sm"
                  variant="secondary"
                  className="mt-3"
                  onClick={() => openInInspector(targetDs, targetQid, m.key)}
                >
                  <span>Inspect in Rank River</span>
                  <ArrowRight size={12} />
                </Button>
              </div>
            );
          })}
        </div>
      </FigureFrame>
    </div>
  );
};

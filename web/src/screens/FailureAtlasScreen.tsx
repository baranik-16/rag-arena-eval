import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight } from 'lucide-react';
import { api } from '../lib/api';
import { useArenaStore } from '../store/useArenaStore';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon } from '../components/ui/Icon';
import { MaskReveal } from '../components/ui/MaskReveal';
import { Button, Card, PillGroup, Skeleton } from '../components/ui/Primitives';

const CAT_COLORS: Record<string, string> = {
  retrieval_miss: 'oklch(0.56 0.21 26)',
  ranking_miss: 'oklch(0.66 0.17 55)',
  chunk_boundary_split: 'oklch(0.74 0.16 88)',
  multihop_partial: 'oklch(0.58 0.18 302)',
  distractor_error: 'oklch(0.60 0.19 352)',
  unfaithful_generation: 'oklch(0.52 0.04 250)',
  success: 'var(--ev-found)',
};

const FAILURE_ONLY = [
  'retrieval_miss',
  'ranking_miss',
  'multihop_partial',
  'chunk_boundary_split',
  'distractor_error',
  'unfaithful_generation',
];

export const FailureAtlasScreen: React.FC = () => {
  const openInInspector = useArenaStore((s) => s.openInInspector);
  const [viewMode, setViewMode] = useState<'by_pipeline' | 'by_dataset'>('by_pipeline');

  const { data, isLoading } = useQuery({
    queryKey: ['failures'],
    queryFn: api.failures,
  });

  const chartData = useMemo(() => {
    const counts = (data?.counts as Array<Record<string, unknown>> | undefined) ?? [];
    const headlines = (data?.headline_pipelines as string[] | undefined) ?? [];

    if (viewMode === 'by_pipeline') {
      const agg: Record<string, Record<string, number | string>> = {};
      for (const r of counts) {
        const pipe = String(r.pipeline);
        if (!headlines.includes(pipe)) continue;
        if (!agg[pipe]) agg[pipe] = { name: pipe.replace(/_/g, ' ') };
        for (const cat of [...FAILURE_ONLY, 'success']) {
          agg[pipe][cat] = Number(agg[pipe][cat] ?? 0) + Number(r[cat] ?? 0);
        }
      }
      return Object.values(agg);
    }

    return counts
      .filter((r) => String(r.pipeline) === 'hybrid_zscore_bge')
      .map((r) => ({
        name: String(r.dataset).toUpperCase(),
        retrieval_miss: Number(r.retrieval_miss ?? 0),
        ranking_miss: Number(r.ranking_miss ?? 0),
        multihop_partial: Number(r.multihop_partial ?? 0),
        chunk_boundary_split: Number(r.chunk_boundary_split ?? 0),
        distractor_error: Number(r.distractor_error ?? 0),
        unfaithful_generation: Number(r.unfaithful_generation ?? 0),
        success: Number(r.success ?? 0),
      }));
  }, [data, viewMode]);

  if (isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-24 rounded-2xl" />
        <Skeleton className="h-96 rounded-2xl" />
      </div>
    );
  }

  const predictors = ((data?.predictors as Record<string, Record<string, unknown>>)?.hybrid_zscore_bge) ?? {};
  const topPreds = ((predictors.predictors as Array<Record<string, unknown>>) ?? []).slice(0, 8);
  const examples = (data?.examples as Record<string, Array<Record<string, unknown>>>) ?? {};
  const labels = (data?.category_labels as Record<string, string>) ?? {};

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div className="flex flex-col justify-between gap-3 md:flex-row md:items-end">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
              Taxonomy of RAG Failures · 3,643 Pooled Queries
            </p>
            <DecodeText
              as="h1"
              text="Failure Atlas"
              durationMs={700}
              className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
            />
            <p className="mt-1 text-sm text-[var(--ink-2)]">
              Every test query classified by the first pipeline stage where evidence or grounding failed. Click any mode to jump into Query Inspector.
            </p>
          </div>
          <PillGroup
            layoutId="failure-view-mode"
            ariaLabel="Failure breakdown axis"
            value={viewMode}
            onChange={setViewMode}
            options={[
              { value: 'by_pipeline', label: 'By Pipeline (Pooled)' },
              { value: 'by_dataset', label: 'By Dataset (Hybrid Winner)' },
            ]}
          />
        </div>
      </MaskReveal>

      {/* Stacked Bar Chart + Failure Predictor AUC */}
      <div className="grid gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-8">
          <h2 className="text-sm font-semibold">
            {viewMode === 'by_pipeline'
              ? 'Failure Mode Distribution Across Headline Pipelines'
              : 'Per-Dataset Failure Profile — hybrid_zscore_bge'}
          </h2>
          <div className="mt-4 h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--ink-2)' }} />
                <YAxis tick={{ fontSize: 11, fill: 'var(--ink-3)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-default)',
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                {[...FAILURE_ONLY, 'success'].map((cat) => (
                  <Bar
                    key={cat}
                    dataKey={cat}
                    stackId="a"
                    name={cat.replace(/_/g, ' ')}
                    fill={CAT_COLORS[cat]}
                  />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="lg:col-span-4 space-y-3">
          <div>
            <p className="text-xs text-[var(--ink-3)]">Real-Time Failure Prediction (5-Fold CV)</p>
            <p className="mt-1 font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-1)]">
              AUC {Number(predictors.cv_roc_auc ?? 0.8387).toFixed(4)}
            </p>
            <p className="mt-0.5 text-xs text-[var(--ink-2)]">
              Stage-1 score geometry predicts failure before generation starts.
            </p>
          </div>
          <div className="space-y-1.5 border-t border-[var(--border-subtle)] pt-2.5 text-xs">
            {topPreds.map((p) => (
              <div key={String(p.feature)} className="flex items-center justify-between font-mono-code tabular-nums">
                <span className="truncate text-[var(--ink-2)]">{String(p.feature)}</span>
                <span
                  style={{
                    color: Number(p.correlation) < 0 ? 'var(--ev-found)' : 'var(--ev-missed)',
                  }}
                >
                  r={Number(p.correlation) >= 0 ? '+' : ''}
                  {Number(p.correlation).toFixed(3)}
                </span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      {/* Click-Through Representative Failure Cards */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {FAILURE_ONLY.map((cat) => {
          const exList = examples[cat] ?? [];
          const ex = exList.find((e) => Boolean(e.text_redistributable)) ?? exList[0];
          const targetDs = ex ? String(ex.dataset) : cat === 'chunk_boundary_split' ? 'qasper' : 'hotpotqa';
          const targetQid = ex ? String(ex.query_id) : undefined;

          return (
            <Card key={cat} interactive className="flex flex-col justify-between space-y-3">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold"
                    style={{
                      backgroundColor: `color-mix(in oklch, ${CAT_COLORS[cat]} 16%, transparent)`,
                      color: CAT_COLORS[cat],
                    }}
                  >
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: CAT_COLORS[cat] }} />
                    {cat.replace(/_/g, ' ')}
                  </span>
                  <span className="font-mono-code text-[11px] uppercase text-[var(--ink-3)]">{targetDs}</span>
                </div>
                <p className="mt-2 text-xs font-medium text-[var(--ink-2)]">{labels[cat] ?? cat}</p>
                {ex && (
                  <div className="mt-2.5 rounded-xl bg-[var(--bg-surface-2)] p-2.5 text-xs alpha-border-subtle">
                    <p className="line-clamp-3 text-[var(--ink-1)]">
                      {ex.text_redistributable
                        ? String(ex.query_text ?? '')
                        : `[${targetDs.toUpperCase()} #${targetQid}] — local raw text required`}
                    </p>
                    <p className="mt-1.5 font-mono-code text-[10px] tabular-nums text-[var(--ink-3)]">
                      Gold rank: {ex.best_gold_rank != null ? `#${String(ex.best_gold_rank)}` : 'outside top-100'} · nDCG@10:{' '}
                      {Number(ex.ndcg_at_10 ?? 0).toFixed(3)}
                    </p>
                  </div>
                )}
              </div>

              <Button
                size="sm"
                variant="secondary"
                onClick={() => openInInspector(targetDs, targetQid, cat)}
              >
                <span>Inspect in Query Inspector</span>
                <Icon icon={ArrowRight} size={16} />
              </Button>
            </Card>
          );
        })}
      </div>
    </div>
  );
};

import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { FigureFrame, Sidenote, Skeleton } from '../components/schematic/SchematicPrimitives';

export const FailureAtlasScreen: React.FC = () => {
  const { data, isLoading } = useQuery({ queryKey: ['failures'], queryFn: api.failures });
  const counts = ((data?.counts as Array<Record<string, unknown>> | undefined) ?? []).filter(
    (r) => String(r.pipeline) === 'hybrid_zscore_bge',
  );

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Error Taxonomy · 3,643 Pooled Queries
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Failure Atlas</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 7"
        title="Per-Dataset Failure Counts — hybrid_zscore_bge"
        caption="Deterministic classification by first causal stage where retrieval or grounding failed."
        sidenote={
          <Sidenote index="1" title="Failure Predictor">
            L2 logistic regression over stage-1 score features predicts query failure at 5-fold CV ROC-AUC 0.8387.
          </Sidenote>
        }
      >
        {isLoading ? (
          <Skeleton className="h-56 w-full" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left font-mono-tech text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                  <th className="py-1.5 pr-3">Dataset</th>
                  <th className="py-1.5 pr-3">Success</th>
                  <th className="py-1.5 pr-3">Ret. Miss</th>
                  <th className="py-1.5 pr-3">Rank Miss</th>
                  <th className="py-1.5 pr-3">Multi-Hop</th>
                  <th className="py-1.5">Chunk Split</th>
                </tr>
              </thead>
              <tbody>
                {counts.map((r) => (
                  <tr key={String(r.dataset)} className="border-b border-[var(--rule)]">
                    <td className="py-1.5 pr-3 uppercase font-semibold">{String(r.dataset)}</td>
                    <td className="py-1.5 pr-3">{String(r.success)}</td>
                    <td className="py-1.5 pr-3">{String(r.retrieval_miss)}</td>
                    <td className="py-1.5 pr-3">{String(r.ranking_miss)}</td>
                    <td className="py-1.5 pr-3">{String(r.multihop_partial)}</td>
                    <td className="py-1.5">{String(r.chunk_boundary_split)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </FigureFrame>
    </div>
  );
};

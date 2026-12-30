import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { Button, FigureFrame, Input, Sidenote, Skeleton, StrategyGlyph } from '../components/schematic/SchematicPrimitives';

export const RouterLabScreen: React.FC = () => {
  const [queryText, setQueryText] = useState('How do transformer attention heads localize syntax in long papers?');
  const { data, isLoading } = useQuery({ queryKey: ['router'], queryFn: api.router });
  const pred = useMutation({ mutationFn: () => api.routerPredict(queryText, 0.015) });

  const lodo = (data?.lodo_generalization as Array<Record<string, unknown>> | undefined) ?? [];

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Learned Query Router · 3,643 Pooled Test Queries
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Router Lab</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 6"
        title="Live Query Router & LODO Generalization"
        caption="Live inference via artifacts/router_model.joblib plus Leave-One-Dataset-Out zero-shot evaluation."
        sidenote={
          <Sidenote index="1" title="Honest LODO Result">
            Ridge (λ=0.015) reaches 0.5282 pooled (−37.7% latency vs rerank), while LODO drops −0.0477 on unseen long-doc Qasper.
          </Sidenote>
        }
      >
        {isLoading ? (
          <Skeleton className="h-56 w-full" />
        ) : (
          <div className="space-y-4">
            <div className="flex flex-col gap-2 sm:flex-row">
              <Input
                value={queryText}
                onChange={(e) => setQueryText(e.target.value)}
                aria-label="Query text for router"
              />
              <Button variant="primary" onClick={() => pred.mutate()} data-testid="router-predict-btn">
                {pred.isPending ? 'Scoring...' : 'Predict Strategy'}
              </Button>
            </div>
            {pred.data && (
              <div className="flex flex-wrap items-center justify-between gap-2 border border-[var(--rule-strong)] bg-[var(--bg-well)] p-3 font-mono-tech text-xs">
                <div className="flex items-center gap-2">
                  <span>Recommended: <strong>{pred.data.recommended_label}</strong></span>
                  <StrategyGlyph family={pred.data.recommended_family} />
                </div>
                <span>Est. latency: {pred.data.expected_latency_ms} ms</span>
              </div>
            )}
            <table className="w-full border-collapse text-left font-mono-tech text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                  <th className="py-1.5 pr-3">Held-Out Dataset</th>
                  <th className="py-1.5 pr-3">Best Single</th>
                  <th className="py-1.5 pr-3">LODO Router</th>
                  <th className="py-1.5">Delta</th>
                </tr>
              </thead>
              <tbody>
                {lodo.map((r) => (
                  <tr key={String(r.held_out_dataset)} className="border-b border-[var(--rule)]">
                    <td className="py-1.5 pr-3 uppercase font-semibold">{String(r.held_out_dataset)}</td>
                    <td className="py-1.5 pr-3">{Number(r['best_single_ndcg@10']).toFixed(4)}</td>
                    <td className="py-1.5 pr-3">{Number(r['lodo_router_ndcg@10']).toFixed(4)}</td>
                    <td className="py-1.5">{Number(r.delta_vs_best_single).toFixed(4)}</td>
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

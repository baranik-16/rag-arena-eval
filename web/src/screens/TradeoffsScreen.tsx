import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api, type LeaderboardRow } from '../lib/api';
import { FigureFrame, MetricValue, Sidenote, Skeleton, StrategyGlyph } from '../components/schematic/SchematicPrimitives';

export const TradeoffsScreen: React.FC = () => {
  const { data: tradeoffs, isLoading } = useQuery({ queryKey: ['tradeoffs'], queryFn: api.tradeoffs });
  const { data: importance } = useQuery({ queryKey: ['importance'], queryFn: api.importance });

  const points = ((tradeoffs?.pareto_points as LeaderboardRow[] | undefined) ?? []).filter((p) => p.is_pareto);
  const factors = ((importance?.main_grid_anova as { factors?: Array<Record<string, unknown>> })?.factors) ?? [];

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Trade-Offs · Pareto Frontier & Type-II ANOVA
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Trade-Offs & Design Knobs</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 5"
        title="Pareto-Optimal Pipelines & ANOVA Importance"
        caption="Measured Pareto frontier points and within-dataset variance explained across the factorial grid."
        sidenote={
          <Sidenote index="1" title="Phase R5 Upgrade">
            Interactive d3-contour Quality Landscape (F4) with draggable probe and global Crossfilter (F13) arrive in Phase R5.
          </Sidenote>
        }
      >
        {isLoading ? (
          <Skeleton className="h-64 w-full" />
        ) : (
          <div className="grid gap-4 lg:grid-cols-2">
            <table className="w-full border-collapse text-left font-mono-tech text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                  <th className="py-1.5 pr-2">Pareto Pipeline</th>
                  <th className="py-1.5 pr-2">Family</th>
                  <th className="py-1.5 pr-2">nDCG@10</th>
                  <th className="py-1.5">p95 ms</th>
                </tr>
              </thead>
              <tbody>
                {points.map((p) => (
                  <tr key={p.pipeline} className="border-b border-[var(--rule)]">
                    <td className="py-1.5 pr-2">{p.display_name}</td>
                    <td className="py-1.5 pr-2"><StrategyGlyph family={p.family} /></td>
                    <td className="py-1.5 pr-2"><MetricValue value={p['ndcg@10']} showBar={false} /></td>
                    <td className="py-1.5">{p.latency_p95_ms.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            <div className="space-y-2">
              <p className="font-mono-tech text-[11px] uppercase text-[var(--ink-3)]">Type-II ANOVA Within-Dataset η²</p>
              {factors.map((f) => (
                <div key={String(f.knob)} className="border border-[var(--rule)] bg-[var(--bg-well)] p-2.5 font-mono-tech text-xs">
                  <div className="flex justify-between">
                    <span className="font-semibold">{String(f.knob)}</span>
                    <span>{(Number(f.eta_sq_within_dataset ?? 0) * 100).toFixed(1)}% (p={Number(f.p_value).toFixed(4)})</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </FigureFrame>
    </div>
  );
};

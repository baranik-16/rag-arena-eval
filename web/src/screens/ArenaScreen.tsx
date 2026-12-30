import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import {
  FigureFrame,
  MetricValue,
  SegmentedControl,
  Sidenote,
  Skeleton,
  StrategyGlyph,
  UncertaintyLegend,
} from '../components/schematic/SchematicPrimitives';

export const ArenaScreen: React.FC = () => {
  const [dataset, setDataset] = useState('macro');
  const [metric, setMetric] = useState('ndcg@10');
  const { data, isLoading } = useQuery({
    queryKey: ['leaderboard', dataset, metric],
    queryFn: () => api.leaderboard(dataset, metric),
  });

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Leaderboard · Uncertainty Typography (F7)
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Pipeline Arena</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 2"
        title="Ranked Pipelines by Dataset and Metric"
        caption="Tabular comparison of all evaluated pipelines. Digit weight and width reflect 95% bootstrap CI width."
        sidenote={
          <Sidenote index="1" title="Controls">
            Use the segmented bar to switch datasets or ranking metrics. Constellation & rail builder arrive in Phase R4.
          </Sidenote>
        }
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              ariaLabel="Dataset"
              value={dataset}
              onChange={setDataset}
              options={[
                { value: 'macro', label: 'Macro' },
                { value: 'scifact', label: 'SciFact' },
                { value: 'fiqa', label: 'FiQA' },
                { value: 'nfcorpus', label: 'NFCorpus' },
                { value: 'hotpotqa', label: 'HotpotQA' },
                { value: 'qasper', label: 'Qasper' },
              ]}
            />
            <SegmentedControl
              ariaLabel="Metric"
              value={metric}
              onChange={setMetric}
              options={[
                { value: 'ndcg@10', label: 'nDCG@10' },
                { value: 'recall@10', label: 'Recall@10' },
                { value: 'mrr@10', label: 'MRR@10' },
                { value: 'latency_p95_ms', label: 'Latency p95' },
                { value: 'cost_usd_per_10k', label: 'Cost/10k' },
              ]}
            />
          </div>
        }
      >
        <UncertaintyLegend className="mb-3" />
        {isLoading ? (
          <Skeleton className="h-72 w-full" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] font-mono-tech text-[11px] text-[var(--ink-3)]">
                  <th className="py-2 pr-3">#</th>
                  <th className="py-2 pr-3">Pipeline</th>
                  <th className="py-2 pr-3">Family</th>
                  <th className="py-2 pr-3">nDCG@10 (95% CI)</th>
                  <th className="py-2 pr-3">Recall@10</th>
                  <th className="py-2 pr-3">p95 ms</th>
                  <th className="py-2">Cost / 10k</th>
                </tr>
              </thead>
              <tbody>
                {(data?.rows ?? []).map((r) => (
                  <tr key={r.pipeline} className="border-b border-[var(--rule)] hover:bg-[var(--bg-hover)]">
                    <td className="py-2 pr-3 font-mono-tech font-semibold">{r.rank}</td>
                    <td className="py-2 pr-3">
                      <span className="font-medium text-[var(--ink-1)]">{r.display_name}</span>
                      {r.is_pareto && (
                        <span className="ml-2 border border-[var(--signal-found)] px-1 font-mono-tech text-[10px] text-[var(--signal-found)]">
                          PARETO
                        </span>
                      )}
                    </td>
                    <td className="py-2 pr-3">
                      <StrategyGlyph family={r.family} />
                    </td>
                    <td className="py-2 pr-3">
                      <MetricValue value={r['ndcg@10']} ciLow={r.ci_low} ciHigh={r.ci_high} />
                    </td>
                    <td className="py-2 pr-3 font-mono-tech">
                      {r['recall@10'] != null ? r['recall@10'].toFixed(4) : '—'}
                    </td>
                    <td className="py-2 pr-3 font-mono-tech">{r.latency_p95_ms.toFixed(1)}</td>
                    <td className="py-2 font-mono-tech">${r.cost_usd_per_10k.toFixed(4)}</td>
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

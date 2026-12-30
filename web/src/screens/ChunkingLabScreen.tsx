import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { FigureFrame, SegmentedControl, Sidenote, Skeleton } from '../components/schematic/SchematicPrimitives';

export const ChunkingLabScreen: React.FC = () => {
  const [strategy, setStrategy] = useState('fixed_256_o20');
  const { data, isLoading } = useQuery({ queryKey: ['chunkingSummary'], queryFn: api.chunkingSummary });

  const qasperRows = (data?.results ?? []).filter((r) => r.dataset === 'qasper');

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Long-Document Chunking · Qasper CC BY 4.0
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Chunking Lab</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 4"
        title="Qasper Chunking Measurements"
        caption="Document nDCG@10, span recall, and evidence-split rate across evaluated strategies."
        sidenote={
          <Sidenote index="1" title="Phase R4 Upgrade">
            Inline Scrub controls (F1) and Quality Landscape contour plot (F4) will be wired here in Phase R4.
          </Sidenote>
        }
        actions={
          <SegmentedControl
            ariaLabel="Chunk strategy"
            value={strategy}
            onChange={setStrategy}
            options={[
              { value: 'fixed_128_o0', label: '128 o0' },
              { value: 'fixed_256_o20', label: '256 o20' },
              { value: 'recursive_256', label: 'Recursive' },
              { value: 'semantic_bge', label: 'Semantic' },
              { value: 'parent_child_128_512', label: 'Parent-Child' },
            ]}
          />
        }
      >
        {isLoading ? (
          <Skeleton className="h-64 w-full" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left font-mono-tech text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                  <th className="py-2 pr-3">Strategy</th>
                  <th className="py-2 pr-3">Retriever</th>
                  <th className="py-2 pr-3">Doc nDCG@10</th>
                  <th className="py-2 pr-3">Span R@10</th>
                  <th className="py-2">Split Rate</th>
                </tr>
              </thead>
              <tbody>
                {qasperRows.slice(0, 18).map((r, i) => (
                  <tr
                    key={i}
                    className={`border-b border-[var(--rule)] ${String(r.strategy) === strategy ? 'bg-[var(--bg-well)] font-semibold' : ''}`}
                  >
                    <td className="py-1.5 pr-3">{String(r.strategy)}</td>
                    <td className="py-1.5 pr-3">{String(r.retriever)}</td>
                    <td className="py-1.5 pr-3">{Number(r['doc_ndcg@10'] ?? 0).toFixed(4)}</td>
                    <td className="py-1.5 pr-3">{Number(r['span_recall@10'] ?? 0).toFixed(4)}</td>
                    <td className="py-1.5">{(Number(r.evidence_split_rate ?? 0) * 100).toFixed(2)}%</td>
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

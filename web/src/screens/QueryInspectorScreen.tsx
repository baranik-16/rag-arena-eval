import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import {
  EvidenceTag,
  FigureFrame,
  SegmentedControl,
  Sidenote,
  Skeleton,
} from '../components/schematic/SchematicPrimitives';

export const QueryInspectorScreen: React.FC = () => {
  const [dataset, setDataset] = useState('hotpotqa');
  const [selectedQid, setSelectedQid] = useState<string | null>(null);

  const { data: listRes, isLoading } = useQuery({
    queryKey: ['queries', dataset],
    queryFn: () => api.queries(dataset, { page: 1, page_size: 40 }),
  });

  const qid = selectedQid ?? listRes?.items[0]?.query_id ?? null;
  const { data: detail } = useQuery({
    queryKey: ['queryDetail', dataset, qid],
    queryFn: () => api.queryDetail(dataset, qid!),
    enabled: Boolean(qid),
  });

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Query Inspector · Rank Table Baseline
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Query Inspector</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 3"
        title="Per-Stage Rank Trace"
        caption="Select a test query to inspect gold document ranks across BM25, BGE Dense, Hybrid Z-Score, and Cross-Encoder Rerank."
        sidenote={
          <Sidenote index="1" title="Upgrading in R5">
            Canvas Rank River (F3), Loupe Compare (F11), and Latency Flame View (F12) replace this table view in Phase R5, keeping this table as the static fallback.
          </Sidenote>
        }
        actions={
          <SegmentedControl
            ariaLabel="Inspector dataset"
            value={dataset}
            onChange={(d) => {
              setDataset(d);
              setSelectedQid(null);
            }}
            options={[
              { value: 'hotpotqa', label: 'HotpotQA' },
              { value: 'qasper', label: 'Qasper' },
              { value: 'scifact', label: 'SciFact' },
              { value: 'fiqa', label: 'FiQA' },
              { value: 'nfcorpus', label: 'NFCorpus' },
            ]}
          />
        }
      >
        {isLoading ? (
          <Skeleton className="h-64 w-full" />
        ) : (
          <div className="grid gap-4 lg:grid-cols-12">
            <div className="max-h-96 overflow-y-auto border border-[var(--rule)] lg:col-span-5">
              {(listRes?.items ?? []).map((it) => (
                <button
                  key={it.query_id}
                  type="button"
                  onClick={() => setSelectedQid(it.query_id)}
                  className={`block w-full border-b border-[var(--rule)] px-3 py-2 text-left text-xs cursor-pointer ${
                    it.query_id === qid ? 'bg-[var(--bg-well)] font-semibold' : 'hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="line-clamp-2 text-[var(--ink-1)]">{it.query_label}</div>
                  <div className="mt-1 font-mono-tech text-[10px] text-[var(--ink-3)]">
                    {it.query_id} · {it.primary_failure}
                  </div>
                </button>
              ))}
            </div>

            <div className="min-w-0 lg:col-span-7">
              {detail ? (
                <div className="space-y-3">
                  <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                    <p className="text-sm font-medium text-[var(--ink-1)]">{detail.query_label}</p>
                    <div className="mt-1.5 flex items-center gap-2">
                      <EvidenceTag found={detail.primary_failure === 'success'} label={detail.primary_failure} />
                    </div>
                  </div>
                  <table className="w-full border-collapse text-left font-mono-tech text-xs">
                    <thead>
                      <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                        <th className="py-1.5 pr-2">Doc ID</th>
                        <th className="py-1.5 pr-2">Gold</th>
                        <th className="py-1.5 pr-2">BM25</th>
                        <th className="py-1.5 pr-2">Dense</th>
                        <th className="py-1.5 pr-2">Fused</th>
                        <th className="py-1.5">Rerank</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.rank_flow.map((rf) => (
                        <tr key={rf.doc_id} className="border-b border-[var(--rule)]">
                          <td className="py-1.5 pr-2">{rf.doc_id}</td>
                          <td className="py-1.5 pr-2">{rf.is_gold ? 'GOLD' : '—'}</td>
                          <td className="py-1.5 pr-2">{rf.bm25_rank ?? 'miss'}</td>
                          <td className="py-1.5 pr-2">{rf.dense_rank ?? 'miss'}</td>
                          <td className="py-1.5 pr-2">{rf.fused_rank ?? 'miss'}</td>
                          <td className="py-1.5">{rf.rerank_rank ?? 'miss'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <Skeleton className="h-48 w-full" />
              )}
            </div>
          </div>
        )}
      </FigureFrame>
    </div>
  );
};

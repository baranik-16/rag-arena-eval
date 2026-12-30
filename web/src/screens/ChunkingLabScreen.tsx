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
import { api } from '../lib/api';
import { DecodeText } from '../components/ui/DecodeText';
import { RubberSlider } from '../components/ui/InteractivePrimitives';
import { MaskReveal, MaskedScroller } from '../components/ui/MaskReveal';
import { Card, EvidenceBadge, PillGroup, Skeleton } from '../components/ui/Primitives';

interface ChunkBound {
  chunk_id: string;
  start_char: number;
  end_char: number;
  n_tokens: number;
}

interface EvidenceSpan {
  query_id: string;
  question: string;
  start_char: number;
  end_char: number;
  text: string;
}

interface PreviewDoc {
  dataset: string;
  doc_id: string;
  title: string;
  licence: string;
  text: string;
  evidence_spans: EvidenceSpan[];
  strategies: Record<string, ChunkBound[]>;
}

const MODE_OPTIONS = [
  { value: 'fixed_o0', label: 'Fixed (0% overlap)' },
  { value: 'fixed_o20', label: 'Fixed (20% overlap)' },
  { value: 'recursive_256', label: 'Recursive 256' },
  { value: 'sentence_256', label: 'Sentence 256' },
  { value: 'semantic_bge', label: 'Semantic BGE' },
  { value: 'parent_child_128_512', label: 'Parent-Child 128→512' },
];

export const ChunkingLabScreen: React.FC = () => {
  const [chunkSize, setChunkSize] = useState(256);
  const [mode, setMode] = useState('fixed_o20');
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  const { data: summary, isLoading } = useQuery({
    queryKey: ['chunkingSummary'],
    queryFn: api.chunkingSummary,
  });

  const activeDocId = selectedDocId ?? (summary?.preview_docs[0]?.doc_id as string | undefined);

  const { data: docRaw } = useQuery({
    queryKey: ['chunkingDoc', activeDocId],
    queryFn: () => api.chunkingDoc('qasper', activeDocId!),
    enabled: Boolean(activeDocId),
  });
  const doc = docRaw as PreviewDoc | undefined;

  const activeStrategyKey = useMemo(() => {
    if (mode === 'fixed_o0') return `fixed_${chunkSize}_o0`;
    if (mode === 'fixed_o20') return `fixed_${chunkSize}_o20`;
    return mode;
  }, [mode, chunkSize]);

  const activeChunks = useMemo(() => {
    if (!doc) return [];
    return doc.strategies[activeStrategyKey] ?? doc.strategies.fixed_256_o20 ?? [];
  }, [doc, activeStrategyKey]);

  // Determine which gold spans are split across chunk boundaries
  const spanDiagnostics = useMemo(() => {
    if (!doc) return [];
    return doc.evidence_spans.map((sp) => {
      const len = Math.max(1, sp.end_char - sp.start_char);
      const maxCov = activeChunks.reduce((acc, ch) => {
        const ov = Math.max(0, Math.min(sp.end_char, ch.end_char) - Math.max(sp.start_char, ch.start_char));
        return Math.max(acc, ov / len);
      }, 0);
      return { ...sp, intact: maxCov >= 0.9, maxCov };
    });
  }, [doc, activeChunks]);

  const splitCount = spanDiagnostics.filter((s) => !s.intact).length;

  // Chart data from Phase 5 Qasper results
  const chartData = useMemo(() => {
    if (!summary?.results) return [];
    const qasperRows = summary.results.filter((r) => r.dataset === 'qasper');
    const byStrat: Record<string, Record<string, number | string>> = {};
    for (const r of qasperRows) {
      const st = String(r.strategy);
      if (!byStrat[st]) {
        byStrat[st] = {
          strategy: st.replace(/_/g, ' '),
          split_pct: Number((Number(r.evidence_split_rate ?? 0) * 100).toFixed(2)),
        };
      }
      const ret = String(r.retriever);
      if (ret === 'bm25') byStrat[st].bm25 = Number(Number(r['doc_ndcg@10'] ?? 0).toFixed(4));
      if (ret === 'dense_bge_small') byStrat[st].bge = Number(Number(r['doc_ndcg@10'] ?? 0).toFixed(4));
      if (ret === 'hybrid_rrf') byStrat[st].hybrid = Number(Number(r['doc_ndcg@10'] ?? 0).toFixed(4));
    }
    return Object.values(byStrat);
  }, [summary]);

  if (isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-24 rounded-2xl" />
        <Skeleton className="h-96 rounded-2xl" />
      </div>
    );
  }

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
            Long-Document Chunking Study · Qasper CC BY 4.0
          </p>
          <DecodeText
            as="h1"
            text="Chunking Lab"
            durationMs={700}
            className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
          />
          <p className="mt-1 text-sm text-[var(--ink-2)]">
            Drag the rubber-band chunk-size slider to watch real paper boundaries move across gold evidence spans.
          </p>
        </div>
      </MaskReveal>

      {/* Controls Card */}
      <Card className="space-y-5">
        <div className="grid gap-5 md:grid-cols-2">
          <div>
            <RubberSlider
              label="Fixed Window Size (tokens) — elastic overscroll at ends"
              min={128}
              max={512}
              step={128}
              value={chunkSize}
              onChange={(v) => {
                setChunkSize(v === 384 ? 256 : v);
                if (!mode.startsWith('fixed_')) setMode('fixed_o20');
              }}
              ticks={[128, 256, 512]}
              formatValue={(v) => `${v} tok`}
            />
          </div>
          <div className="space-y-2">
            <label htmlFor="qasper-doc-select" className="block text-xs font-medium text-[var(--ink-2)]">
              Real Qasper Research Paper (CC BY 4.0)
            </label>
            <select
              id="qasper-doc-select"
              value={activeDocId ?? ''}
              onChange={(e) => setSelectedDocId(e.target.value)}
              className="min-h-[44px] w-full rounded-xl bg-[var(--bg-surface-2)] px-3 text-sm text-[var(--ink-1)] alpha-border"
            >
              {(summary?.preview_docs ?? []).map((d) => (
                <option key={String(d.doc_id)} value={String(d.doc_id)}>
                  {String(d.title).slice(0, 82)} ({String(d.n_evidence_spans)} gold spans)
                </option>
              ))}
            </select>
          </div>
        </div>

        <PillGroup
          layoutId="chunk-mode-pill"
          ariaLabel="Chunking strategy"
          options={MODE_OPTIONS}
          value={mode}
          onChange={setMode}
        />
      </Card>

      {/* Document Viewer with Mask-Revealed Chunk Boundaries + Gold Evidence Highlight */}
      {doc && (
        <div className="grid gap-5 lg:grid-cols-12">
          <Card className="lg:col-span-8">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[var(--ink-1)]">{doc.title}</h2>
                <p className="font-mono-code text-[11px] text-[var(--ink-3)]">
                  Strategy: {activeStrategyKey} · {activeChunks.length} chunks in excerpt · {doc.licence}
                </p>
              </div>
              <EvidenceBadge
                found={splitCount === 0}
                label={
                  splitCount === 0
                    ? `All ${spanDiagnostics.length} spans intact`
                    : `${splitCount}/${spanDiagnostics.length} spans split`
                }
              />
            </div>

            <MaskedScroller className="max-h-[430px] space-y-2.5 pr-1">
              {activeChunks.slice(0, 14).map((ch, idx) => {
                const overlappingSpans = spanDiagnostics.filter(
                  (sp) => sp.start_char < ch.end_char && sp.end_char > ch.start_char,
                );
                const hasSplit = overlappingSpans.some((s) => !s.intact);
                const hasIntact = overlappingSpans.some((s) => s.intact);
                const sliceText = doc.text.slice(ch.start_char, ch.end_char);

                return (
                  <MaskReveal key={`${activeStrategyKey}-${ch.chunk_id}`} delay={Math.min(idx * 0.02, 0.2)}>
                    <div
                      className={`rounded-xl p-3 text-xs leading-relaxed ${
                        hasSplit
                          ? 'evidence-missed-hatch border border-[var(--ev-missed-border)]'
                          : hasIntact
                            ? 'bg-[var(--ev-found-bg)] border border-[var(--ev-found-border)]'
                            : 'bg-[var(--bg-surface-2)] alpha-border-subtle'
                      }`}
                    >
                      <div className="mb-1.5 flex items-center justify-between font-mono-code text-[10px] text-[var(--ink-3)]">
                        <span>
                          Chunk #{idx + 1} · {ch.n_tokens} tok · chars [{ch.start_char}–{ch.end_char}]
                        </span>
                        {hasSplit ? (
                          <span className="font-semibold text-[var(--ev-missed)]">✂ Evidence split</span>
                        ) : hasIntact ? (
                          <span className="font-semibold text-[var(--ev-found)]">✓ Contains intact evidence</span>
                        ) : null}
                      </div>
                      <p className="text-[var(--ink-2)]">{sliceText.slice(0, 420)}{sliceText.length > 420 ? '…' : ''}</p>
                    </div>
                  </MaskReveal>
                );
              })}
            </MaskedScroller>
          </Card>

          {/* Gold Evidence Span Status Sidebar */}
          <Card className="lg:col-span-4">
            <h3 className="text-sm font-semibold">Gold Evidence Spans</h3>
            <p className="mt-1 text-xs text-[var(--ink-3)]">
              A span is intact when ≥ 90% of its characters reside inside a single chunk.
            </p>
            <MaskedScroller className="mt-3 max-h-[400px] space-y-2.5 pr-1">
              {spanDiagnostics.map((sp, i) => (
                <div
                  key={`${sp.query_id}-${i}`}
                  className="rounded-xl bg-[var(--bg-surface-2)] p-3 text-xs alpha-border-subtle"
                >
                  <div className="flex items-center justify-between gap-2">
                    <EvidenceBadge
                      found={sp.intact}
                      label={sp.intact ? 'Intact' : `Split (${Math.round(sp.maxCov * 100)}%)`}
                    />
                    <span className="font-mono-code text-[10px] text-[var(--ink-3)]">
                      [{sp.start_char}–{sp.end_char}]
                    </span>
                  </div>
                  <p className="mt-2 font-medium text-[var(--ink-1)]">{sp.question}</p>
                  <p className="mt-1 line-clamp-3 text-[var(--ink-2)]">“{sp.text}”</p>
                </div>
              ))}
            </MaskedScroller>
          </Card>
        </div>
      )}

      {/* Empirical Curves: Retrieval Quality & Evidence-Split Rate */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <h3 className="text-sm font-semibold">Qasper Doc nDCG@10 by Chunking Strategy</h3>
          <p className="mt-0.5 text-xs text-[var(--ink-3)]">
            Chunking lifts BGE-small +26.8% over unchunked papers (`0.1751 → 0.2221` semantic).
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 38 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="strategy" angle={-28} textAnchor="end" tick={{ fontSize: 10, fill: 'var(--ink-3)' }} interval={0} />
                <YAxis domain={[0, 0.36]} tick={{ fontSize: 11, fill: 'var(--ink-3)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-default)',
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="bm25" name="BM25" fill="var(--strat-lexical)" radius={[4, 4, 0, 0]} />
                <Bar dataKey="bge" name="Dense BGE" fill="var(--strat-dense)" radius={[4, 4, 0, 0]} />
                <Bar dataKey="hybrid" name="Hybrid RRF" fill="var(--strat-hybrid)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <h3 className="text-sm font-semibold">Evidence-Split Rate (%) Across Strategies</h3>
          <p className="mt-0.5 text-xs text-[var(--ink-3)]">
            Drops from 39.24% (fixed 128 no-overlap) to 0.02% (parent-child 128→512).
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 38 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="strategy" angle={-28} textAnchor="end" tick={{ fontSize: 10, fill: 'var(--ink-3)' }} interval={0} />
                <YAxis unit="%" tick={{ fontSize: 11, fill: 'var(--ink-3)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-default)',
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="split_pct" name="Evidence-Split Rate %" fill="var(--ev-missed)" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
};

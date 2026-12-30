import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { QualityLandscape, type LandscapeSurface } from '../components/schematic/QualityLandscape';
import {
  EvidenceTag,
  FigureFrame,
  SegmentedControl,
  Sidenote,
  Skeleton,
} from '../components/schematic/SchematicPrimitives';
import { Scrub } from '../components/schematic/Scrub';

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

export const ChunkingLabScreen: React.FC = () => {
  const [chunkSize, setChunkSize] = useState(256);
  const [overlap, setOverlap] = useState(20);
  const [specialMode, setSpecialMode] = useState<'fixed' | 'recursive_256' | 'semantic_bge' | 'parent_child_128_512'>('fixed');
  const [retriever, setRetriever] = useState<'bm25' | 'dense_bge_small' | 'hybrid_rrf'>('dense_bge_small');
  const [prevChunkTrail, setPrevChunkTrail] = useState<number | null>(null);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  const { data: summary, isLoading } = useQuery({
    queryKey: ['chunkingSummary'],
    queryFn: api.chunkingSummary,
  });
  const { data: landscapeRaw } = useQuery({
    queryKey: ['landscape'],
    queryFn: api.landscape,
  });

  const activeDocId = selectedDocId ?? (summary?.preview_docs[0]?.doc_id as string | undefined);
  const { data: docRaw } = useQuery({
    queryKey: ['chunkingDoc', activeDocId],
    queryFn: () => api.chunkingDoc('qasper', activeDocId!),
    enabled: Boolean(activeDocId),
  });
  const doc = docRaw as PreviewDoc | undefined;

  const activeStrategyKey =
    specialMode === 'fixed' ? `fixed_${chunkSize}_o${overlap}` : specialMode;

  const activeChunks = useMemo(() => {
    if (!doc) return [];
    return doc.strategies[activeStrategyKey] ?? doc.strategies.fixed_256_o20 ?? [];
  }, [doc, activeStrategyKey]);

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

  // Current measured Qasper row for activeStrategyKey + retriever
  const currentMetrics = useMemo(() => {
    const rows = summary?.results ?? [];
    return rows.find(
      (r) => r.dataset === 'qasper' && String(r.strategy) === activeStrategyKey && String(r.retriever) === retriever,
    );
  }, [summary, activeStrategyKey, retriever]);

  const prevMetrics = useMemo(() => {
    if (prevChunkTrail === null || specialMode !== 'fixed') return null;
    const prevKey = `fixed_${prevChunkTrail}_o${overlap}`;
    return (summary?.results ?? []).find(
      (r) => r.dataset === 'qasper' && String(r.strategy) === prevKey && String(r.retriever) === retriever,
    );
  }, [summary, prevChunkTrail, overlap, retriever, specialMode]);

  // Landscape data for F4 (chunk_size x overlap -> doc_ndcg@10)
  const chunkLandscape = useMemo(() => {
    const cq = landscapeRaw?.chunking_qasper as
      | {
          evaluated_points: Array<Record<string, unknown>>;
          surfaces: Record<string, LandscapeSurface>;
        }
      | undefined;
    if (!cq) return null;
    const pts = cq.evaluated_points
      .filter((p) => String(p.retriever) === retriever)
      .map((p) => ({
        id: `${p.strategy}_${p.retriever}`,
        label: String(p.strategy),
        x: Number(p.chunk_size),
        y: Number(p.overlap_pct),
        z: Number(p['doc_ndcg@10']),
        ciLow: Number(p.ci_low),
        ciHigh: Number(p.ci_high),
        meta: `split ${(Number(p.evidence_split_rate) * 100).toFixed(1)}%`,
      }));
    const surface = cq.surfaces[retriever];
    return surface ? { pts, surface } : null;
  }, [landscapeRaw, retriever]);

  if (isLoading) return <Skeleton className="h-96 w-full" />;

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Chunking Study · Scrubbable Parameters (F1) · Quality Landscape (F4) · Qasper CC BY 4.0
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Chunking Lab</h1>

        {/* Inline F1 Scrubbable Prose Control */}
        <div className="mt-3 border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-3.5 text-sm leading-relaxed">
          Evaluate Qasper papers with{' '}
          <Scrub
            label="Chunk size in tokens"
            value={chunkSize}
            onChange={(v) => {
              setSpecialMode('fixed');
              setChunkSize(v);
            }}
            onDragStateChange={(dragging, prev) => setPrevChunkTrail(dragging ? prev : null)}
            min={128}
            max={512}
            evaluatedValues={[128, 256, 512]}
            unit="tokens"
          />{' '}
          and{' '}
          <Scrub
            label="Chunk overlap percentage"
            value={overlap}
            onChange={(v) => {
              setSpecialMode('fixed');
              setOverlap(v);
            }}
            min={0}
            max={20}
            evaluatedValues={[0, 20]}
            unit="% overlap"
          />{' '}
          on <code className="font-mono-tech text-xs">{retriever}</code> → measured nDCG@10:{' '}
          <strong className="font-metric-var">
            {currentMetrics ? Number(currentMetrics['ndcg@10']).toFixed(4) : '—'}
          </strong>
          {prevMetrics && (
            <span className="ml-1.5 font-mono-tech text-xs text-[var(--ink-3)]">
              (prev: {Number(prevMetrics['ndcg@10']).toFixed(4)})
            </span>
          )}{' '}
          · Evidence-split rate:{' '}
          <strong className="font-mono-tech">
            {currentMetrics ? `${(Number(currentMetrics.evidence_split_rate) * 100).toFixed(2)}%` : '—'}
          </strong>
        </div>
      </header>

      {/* Fig 4.1 — Real Qasper Paper Boundary Inspector */}
      <FigureFrame
        figNumber="FIG. 4.1"
        title="Qasper Document Chunk Boundaries vs. Gold Evidence Spans"
        caption="Boundaries from the active chunker overlaid on a real Qasper CC-BY-4.0 paper excerpt. Intact evidence uses solid green; split spans use hatched crimson."
        sidenote={
          <Sidenote index="1" title="Span Rule">
            A gold evidence span is counted as intact if at least 90% of its characters reside within a single chunk.
          </Sidenote>
        }
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              ariaLabel="Chunker mode"
              value={specialMode}
              onChange={setSpecialMode}
              options={[
                { value: 'fixed', label: `Fixed ${chunkSize} o${overlap}` },
                { value: 'recursive_256', label: 'Recursive 256' },
                { value: 'semantic_bge', label: 'Semantic BGE' },
                { value: 'parent_child_128_512', label: 'Parent-Child' },
              ]}
            />
            <SegmentedControl
              ariaLabel="Retriever"
              value={retriever}
              onChange={setRetriever}
              options={[
                { value: 'bm25', label: 'BM25' },
                { value: 'dense_bge_small', label: 'Dense BGE' },
                { value: 'hybrid_rrf', label: 'Hybrid RRF' },
              ]}
            />
          </div>
        }
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <select
            aria-label="Select Qasper research paper"
            value={activeDocId ?? ''}
            onChange={(e) => setSelectedDocId(e.target.value)}
            className="min-h-[36px] max-w-xl flex-1 border border-[var(--rule-strong)] bg-[var(--bg-well)] px-2.5 font-mono-tech text-xs text-[var(--ink-1)]"
          >
            {(summary?.preview_docs ?? []).map((d) => (
              <option key={String(d.doc_id)} value={String(d.doc_id)}>
                {String(d.title).slice(0, 78)} ({String(d.n_evidence_spans)} spans)
              </option>
            ))}
          </select>
          <EvidenceTag
            found={splitCount === 0}
            label={
              splitCount === 0
                ? `${spanDiagnostics.length}/${spanDiagnostics.length} spans intact`
                : `${splitCount}/${spanDiagnostics.length} spans split`
            }
          />
        </div>

        {doc && (
          <div className="grid gap-4 lg:grid-cols-12">
            {/* Document chunks column */}
            <div className="max-h-[420px] space-y-2 overflow-y-auto border border-[var(--rule)] bg-[var(--bg-paper)] p-3 lg:col-span-8">
              {activeChunks.slice(0, 12).map((ch, idx) => {
                const overlapping = spanDiagnostics.filter(
                  (sp) => sp.start_char < ch.end_char && sp.end_char > ch.start_char,
                );
                const hasSplit = overlapping.some((s) => !s.intact);
                const hasIntact = overlapping.some((s) => s.intact);
                const slice = doc.text.slice(ch.start_char, ch.end_char);
                return (
                  <div
                    key={ch.chunk_id}
                    className={`border p-2.5 text-xs leading-relaxed ${
                      hasSplit
                        ? 'hatch-lost border-[var(--signal-lost)]'
                        : hasIntact
                          ? 'border-[var(--signal-found)] bg-[var(--signal-found-tint)]'
                          : 'border-[var(--rule)] bg-[var(--bg-panel)]'
                    }`}
                  >
                    <div className="mb-1 flex items-center justify-between font-mono-tech text-[10px] text-[var(--ink-3)]">
                      <span>
                        CHUNK {String(idx + 1).padStart(2, '0')} · {ch.n_tokens} tok · [{ch.start_char}–{ch.end_char}]
                      </span>
                      {hasSplit ? (
                        <span className="font-semibold text-[var(--signal-lost)]">SPLIT BOUNDARY</span>
                      ) : hasIntact ? (
                        <span className="font-semibold text-[var(--signal-found)]">INTACT EVIDENCE</span>
                      ) : null}
                    </div>
                    <p className="text-[var(--ink-2)]">{slice.slice(0, 360)}{slice.length > 360 ? '…' : ''}</p>
                  </div>
                );
              })}
            </div>

            {/* Right margin: Gold evidence spans list */}
            <div className="max-h-[420px] space-y-2 overflow-y-auto lg:col-span-4">
              {spanDiagnostics.map((sp, i) => (
                <div key={`${sp.query_id}-${i}`} className="border border-[var(--rule)] bg-[var(--bg-well)] p-2.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <EvidenceTag found={sp.intact} label={sp.intact ? 'Intact' : `Split (${Math.round(sp.maxCov * 100)}%)`} />
                    <span className="font-mono-tech text-[10px] text-[var(--ink-3)]">[{sp.start_char}–{sp.end_char}]</span>
                  </div>
                  <p className="mt-1.5 font-medium text-[var(--ink-1)]">{sp.question}</p>
                  <p className="mt-1 line-clamp-3 text-[var(--ink-2)]">&ldquo;{sp.text}&rdquo;</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </FigureFrame>

      {/* Fig 4.2 — F4 Quality Landscape (d3-contour over Chunk Size x Overlap) */}
      {chunkLandscape && (
        <FigureFrame
          figNumber="FIG. 4.2"
          title={`Chunking Quality Landscape — ${retriever} (F4)`}
          caption="Evaluated fixed-window points plotted as solid dots over dashed IDW-interpolated contours (labelled 'estimated'). Drag the red crosshair probe or use arrow keys to inspect."
          sidenote={
            <Sidenote index="2" title="Ghost Trail">
              Click any evaluated dot on the landscape to snap the scrub controls above to that chunk size and overlap.
            </Sidenote>
          }
        >
          <QualityLandscape
            title={`Qasper ${retriever} chunking landscape`}
            xLabel="Chunk Size (tokens)"
            yLabel="Overlap (%)"
            zLabel="Qasper Doc nDCG@10"
            surface={chunkLandscape.surface}
            points={chunkLandscape.pts}
            formatX={(v) => `${Math.round(v)}`}
            formatY={(v) => `${Math.round(v)}%`}
            onSelectPoint={(pt) => {
              setSpecialMode('fixed');
              setChunkSize(Math.round(pt.x));
              setOverlap(Math.round(pt.y));
            }}
          />
        </FigureFrame>
      )}
    </div>
  );
};

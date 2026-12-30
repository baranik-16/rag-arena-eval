import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useVirtualizer } from '@tanstack/react-virtual';
import { PushPin } from '@phosphor-icons/react';
import { api, type QueryDetail } from '../lib/api';
import { useArenaStore } from '../store/useArenaStore';
import { RankRiverCanvas, type RankStrand } from '../components/schematic/RankRiverCanvas';
import {
  Button,
  EvidenceTag,
  FigureFrame,
  Input,
  SegmentedControl,
  Sidenote,
  Skeleton,
} from '../components/schematic/SchematicPrimitives';

const FAILURE_FILTERS = [
  { value: 'all', label: 'All' },
  { value: 'retrieval_miss', label: 'Ret. Miss' },
  { value: 'ranking_miss', label: 'Rank Miss' },
  { value: 'multihop_partial', label: 'Multi-Hop' },
  { value: 'chunk_boundary_split', label: 'Chunk Split' },
  { value: 'distractor_error', label: 'Distractor' },
  { value: 'success', label: 'Success' },
];

const COMPARE_PIPELINES = [
  { id: 'bm25_default', label: 'BM25 Default' },
  { id: 'dense_bge_small', label: 'Dense BGE-small' },
  { id: 'hybrid_zscore_bge', label: 'Hybrid Z-Score' },
  { id: 'hybrid_rrf_bge_rerank', label: 'Hybrid + Rerank' },
];

const STAGE_COLORS: Record<string, string> = {
  encode: 'var(--pen-dense)',
  search: 'var(--pen-lexical)',
  fuse: 'var(--pen-hybrid)',
  rerank: 'var(--pen-reranked)',
  read: 'var(--pen-finetuned)',
};

export const QueryInspectorScreen: React.FC = () => {
  const inspectorTarget = useArenaStore((s) => s.inspectorTarget);
  const boardCards = useArenaStore((s) => s.boardCards);
  const pinBoardCard = useArenaStore((s) => s.pinBoardCard);
  const pushToast = useArenaStore((s) => s.pushToast);

  const [dataset, setDataset] = useState(inspectorTarget.dataset || 'hotpotqa');
  const [failureFilter, setFailureFilter] = useState(inspectorTarget.failureFilter || 'all');
  const [search, setSearch] = useState('');
  const [focusIdx, setFocusIdx] = useState(0);
  const [selectedQid, setSelectedQid] = useState<string | null>(inspectorTarget.queryId ?? null);
  const [peekOpen, setPeekOpen] = useState(false);

  const [viewTab, setViewTab] = useState<'river' | 'loupe' | 'flame'>('river');
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  // F11 Loupe Compare state
  const [pipeA, setPipeA] = useState('bm25_default');
  const [pipeB, setPipeB] = useState('hybrid_rrf_bge_rerank');
  const [loupeSplit, setLoupeSplit] = useState(50);

  // F12 Flame brush-to-zoom range [0..1]
  const [flameZoom, setFlameZoom] = useState<[number, number]>([0, 1]);

  useEffect(() => {
    if (inspectorTarget.dataset) setDataset(inspectorTarget.dataset);
    if (inspectorTarget.failureFilter) setFailureFilter(inspectorTarget.failureFilter);
    if (inspectorTarget.queryId) setSelectedQid(inspectorTarget.queryId);
  }, [inspectorTarget]);

  const { data: listRes, isLoading: listLoading } = useQuery({
    queryKey: ['queries', dataset, failureFilter, search],
    queryFn: () => api.queries(dataset, { page: 1, page_size: 100, failure: failureFilter, search }),
  });

  const items = useMemo(() => listRes?.items ?? [], [listRes]);

  useEffect(() => {
    if (!items.length) return;
    if (!selectedQid || !items.some((i) => i.query_id === selectedQid)) {
      setSelectedQid(items[0].query_id);
      setFocusIdx(0);
    }
  }, [items, selectedQid]);

  // F2 j/k + Space peek navigation in query list
  useEffect(() => {
    const isInput = (t: EventTarget | null) =>
      t instanceof HTMLElement && ['input', 'textarea', 'select'].includes(t.tagName.toLowerCase());
    const onKey = (e: KeyboardEvent) => {
      if (isInput(e.target) || useArenaStore.getState().paletteOpen) return;
      if (e.key === 'j') {
        e.preventDefault();
        setFocusIdx((i) => {
          const next = Math.min(Math.max(0, items.length - 1), i + 1);
          if (items[next]) setSelectedQid(items[next].query_id);
          return next;
        });
      } else if (e.key === 'k') {
        e.preventDefault();
        setFocusIdx((i) => {
          const next = Math.max(0, i - 1);
          if (items[next]) setSelectedQid(items[next].query_id);
          return next;
        });
      } else if (e.key === ' ') {
        e.preventDefault();
        setPeekOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [items]);

  const { data: detail, isLoading: detailLoading } = useQuery({
    queryKey: ['queryDetail', dataset, selectedQid],
    queryFn: () => api.queryDetail(dataset, selectedQid!),
    enabled: Boolean(selectedQid),
  });
  const { data: rankFlowRaw } = useQuery({
    queryKey: ['rankFlow', dataset, selectedQid],
    queryFn: () => api.rankFlow(dataset, selectedQid!),
    enabled: Boolean(selectedQid),
  });
  const { data: latencyRaw } = useQuery({
    queryKey: ['queryLatency', dataset, selectedQid],
    queryFn: () => api.queryLatency(dataset, selectedQid!),
    enabled: Boolean(selectedQid) && viewTab === 'flame',
  });

  const parentRef = useRef<HTMLDivElement | null>(null);
  const virtualizer = useVirtualizer({
    count: items.length,
    getScrollElement: () => parentRef.current,
    estimateSize: () => 68,
    overscan: 6,
  });

  const strands = useMemo(
    () => ((rankFlowRaw?.strands as RankStrand[] | undefined) ?? []),
    [rankFlowRaw],
  );
  const stageLabels = useMemo(
    () => ((rankFlowRaw?.stage_labels as string[] | undefined) ?? ['BM25', 'BGE Dense', 'Z-Score Fusion', 'Cross-Encoder']),
    [rankFlowRaw],
  );

  // Locate passage metadata across any pipeline for the clicked strand
  const inspectedPassage = useMemo(() => {
    if (!detail) return null;
    const targetId = selectedDocId ?? strands[0]?.doc_id;
    if (!targetId) return null;
    for (const p of Object.values(detail.pipelines)) {
      const hit = p.top10.find((h) => h.doc_id === targetId);
      if (hit) return hit;
    }
    return null;
  }, [detail, selectedDocId, strands]);

  // F11 Loupe Compare diff computation (added / removed / moved)
  const loupeDiff = useMemo(() => {
    if (!detail) return { rowsA: [], rowsB: [] };
    const topA = detail.pipelines[pipeA]?.top10 ?? [];
    const topB = detail.pipelines[pipeB]?.top10 ?? [];
    const rankA = new Map(topA.map((h) => [h.doc_id, h.rank]));
    const rankB = new Map(topB.map((h) => [h.doc_id, h.rank]));

    const rowsA = topA.map((h) => {
      const rb = rankB.get(h.doc_id);
      const status = rb === undefined ? 'removed' : rb === h.rank ? 'same' : `moved (${h.rank}→${rb})`;
      return { ...h, status };
    });
    const rowsB = topB.map((h) => {
      const ra = rankA.get(h.doc_id);
      const status = ra === undefined ? 'added' : ra === h.rank ? 'same' : `moved (${ra}→${h.rank})`;
      return { ...h, status };
    });
    return { rowsA, rowsB };
  }, [detail, pipeA, pipeB]);

  const pinCurrentQuery = (d: QueryDetail) => {
    const added = pinBoardCard({
      id: `q:${d.dataset}:${d.query_id}`,
      kind: 'query',
      title: d.query_label,
      subtitle: `${d.dataset.toUpperCase()} · ${d.query_id} · ${d.primary_failure}`,
      dataset: d.dataset,
      refId: d.query_id,
      failure: d.primary_failure,
      note: '',
    });
    pushToast(added ? 'Pinned query to Investigation Board' : 'Unpinned query from Board', { tone: 'found' });
  };

  return (
    <div className="space-y-5 pb-10">
      <header className="flex flex-col justify-between gap-3 border-b border-[var(--rule-strong)] pb-4 md:flex-row md:items-end">
        <div>
          <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
            Forensic Query Inspector · Rank River (F3) · Loupe Compare (F11) · Latency Flame (F12)
          </p>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Query Inspector</h1>
        </div>
        <SegmentedControl
          ariaLabel="Dataset"
          value={dataset}
          onChange={(d) => {
            setDataset(d);
            setSelectedQid(null);
            setSelectedDocId(null);
          }}
          options={[
            { value: 'hotpotqa', label: 'HotpotQA (CC)' },
            { value: 'qasper', label: 'Qasper (CC)' },
            { value: 'scifact', label: 'SciFact' },
            { value: 'fiqa', label: 'FiQA' },
            { value: 'nfcorpus', label: 'NFCorpus' },
          ]}
        />
      </header>

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left Virtualized Query List */}
        <div className="min-w-0 space-y-2.5 border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-3 lg:col-span-4">
          <Input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter query text or ID..."
            aria-label="Filter queries"
          />
          <div className="flex flex-wrap gap-1">
            {FAILURE_FILTERS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setFailureFilter(opt.value)}
                className={`border px-2 py-0.5 font-mono-tech text-[10px] cursor-pointer ${
                  failureFilter === opt.value
                    ? 'border-[var(--ink-1)] bg-[var(--ink-1)] text-[var(--bg-paper)] font-semibold'
                    : 'border-[var(--rule)] bg-[var(--bg-well)] text-[var(--ink-2)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="font-mono-tech text-[10px] text-[var(--ink-3)]">
            {items.length} queries · <kbd className="kbd-key">j</kbd>/<kbd className="kbd-key">k</kbd> step · <kbd className="kbd-key">Space</kbd> peek
          </div>

          {listLoading ? (
            <Skeleton className="h-72 w-full" />
          ) : (
            <div ref={parentRef} className="h-[520px] overflow-y-auto border border-[var(--rule)]">
              <div style={{ height: `${virtualizer.getTotalSize()}px`, position: 'relative', width: '100%' }}>
                {virtualizer.getVirtualItems().map((vRow) => {
                  const it = items[vRow.index];
                  const active = it.query_id === selectedQid;
                  const pinned = boardCards.some((c) => c.id === `q:${it.dataset}:${it.query_id}`);
                  return (
                    <div
                      key={it.query_id}
                      style={{
                        position: 'absolute',
                        top: 0,
                        left: 0,
                        width: '100%',
                        transform: `translateY(${vRow.start}px)`,
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedQid(it.query_id);
                          setFocusIdx(vRow.index);
                          setSelectedDocId(null);
                        }}
                        className={`block w-full border-b border-[var(--rule)] px-2.5 py-2 text-left text-xs cursor-pointer ${
                          active ? 'bg-[var(--bg-well)] border-l-2 border-l-[var(--ink-1)] font-semibold' : 'hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <div className="line-clamp-2 text-[var(--ink-1)]">{it.query_label}</div>
                        <div className="mt-1 flex items-center justify-between font-mono-tech text-[10px] text-[var(--ink-3)]">
                          <span>{it.primary_failure}</span>
                          <span>{pinned ? 'PINNED' : `nDCG ${(it.pipeline_summary?.hybrid_zscore_bge?.['ndcg@10'] ?? 0).toFixed(2)}`}</span>
                        </div>
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Right Forensic Panel */}
        <div className="min-w-0 space-y-4 lg:col-span-8">
          {detailLoading || !detail ? (
            <Skeleton className="h-96 w-full" />
          ) : (
            <>
              {/* Query Header + Pin to Board */}
              <div className="border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2 font-mono-tech text-[11px] text-[var(--ink-3)]">
                      <span className="uppercase">{detail.dataset}</span>
                      <span>·</span>
                      <span>{detail.query_id}</span>
                      <EvidenceTag found={detail.primary_failure === 'success'} label={detail.primary_failure} />
                    </div>
                    <h2 className="mt-1.5 font-display text-lg font-bold text-[var(--ink-1)]">
                      {detail.query_label}
                    </h2>
                    {detail.answers.length > 0 && (
                      <p className="mt-1 font-mono-tech text-xs text-[var(--signal-found)]">
                        Gold answer: {detail.answers[0]}
                      </p>
                    )}
                    {!detail.text_redistributable && (
                      <p className="mt-1 font-mono-tech text-[11px] text-[var(--ink-3)]">
                        Passage text omitted per {detail.dataset} licence; ranks, scores, and gold flags are measured.
                      </p>
                    )}
                  </div>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => pinCurrentQuery(detail)}
                    data-testid="pin-query-btn"
                  >
                    <PushPin size={14} />
                    <span>
                      {boardCards.some((c) => c.id === `q:${detail.dataset}:${detail.query_id}`)
                        ? 'Pinned to Board'
                        : 'Pin to Board'}
                    </span>
                  </Button>
                </div>

                {/* Peek Summary Bar (Space key) */}
                {peekOpen && (
                  <div className="mt-3 grid grid-cols-2 gap-2 border-t border-[var(--rule)] pt-2.5 font-mono-tech text-[11px] sm:grid-cols-4">
                    {COMPARE_PIPELINES.map((cp) => {
                      const pr = detail.pipelines[cp.id];
                      return (
                        <div key={cp.id} className="border border-[var(--rule)] bg-[var(--bg-well)] p-2">
                          <div className="text-[10px] text-[var(--ink-3)]">{cp.label}</div>
                          <div className="font-semibold">nDCG {pr ? pr['ndcg@10'].toFixed(3) : '—'}</div>
                          <div className="text-[10px] text-[var(--ink-2)]">
                            best gold: {pr?.best_gold_rank ? `#${pr.best_gold_rank}` : 'miss'}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* View Mode Switcher: F3 Rank River | F11 Loupe Compare | F12 Latency Flame */}
              <FigureFrame
                figNumber={viewTab === 'river' ? 'FIG. 3.1' : viewTab === 'loupe' ? 'FIG. 3.2' : 'FIG. 3.3'}
                title={
                  viewTab === 'river'
                    ? 'Rank River (Canvas Stage Flow)'
                    : viewTab === 'loupe'
                      ? 'Loupe Compare (Split Divider)'
                      : 'Latency Flame Timeline (Brush-to-Zoom)'
                }
                caption={
                  viewTab === 'river'
                    ? 'Traces top documents across BM25, BGE Dense, Z-Score Fusion, and Cross-Encoder Rerank. Gold evidence lost past top-10 shows a DROPPED HERE marker.'
                    : viewTab === 'loupe'
                      ? 'Drag the divider or press Left/Right arrow keys to compare two pipelines side by side with added/removed/moved diff tags.'
                      : 'Measured median p50 latency per pipeline stage on NVIDIA RTX 4050. Drag range handles to zoom into fine stages.'
                }
                sidenote={
                  <Sidenote index={focusIdx + 1} title="Evidence">
                    Gold docs: {detail.n_gold}. Hybrid Z-Score hits@10: {detail.pipelines.hybrid_zscore_bge?.['gold_hits@10'] ?? 0}/{detail.n_gold}.
                  </Sidenote>
                }
                actions={
                  <SegmentedControl
                    ariaLabel="Inspector visualization mode"
                    value={viewTab}
                    onChange={setViewTab}
                    options={[
                      { value: 'river', label: 'Rank River (F3)' },
                      { value: 'loupe', label: 'Loupe Compare (F11)' },
                      { value: 'flame', label: 'Latency Flame (F12)' },
                    ]}
                  />
                }
              >
                {/* ==================== F3: RANK RIVER + PASSAGE SIDE PANEL ==================== */}
                {viewTab === 'river' && (
                  <div className="space-y-4">
                    <RankRiverCanvas
                      stageLabels={stageLabels}
                      strands={strands}
                      selectedDocId={selectedDocId ?? strands[0]?.doc_id ?? null}
                      onSelectDoc={setSelectedDocId}
                    />

                    {/* Clicked Strand Passage Side Panel */}
                    {inspectedPassage && (
                      <div className="border border-[var(--rule-strong)] bg-[var(--bg-well)] p-3 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rule)] pb-1.5">
                          <span className="font-mono-tech font-semibold text-[var(--ink-1)]">
                            {inspectedPassage.title} ({inspectedPassage.doc_id})
                          </span>
                          <EvidenceTag found={inspectedPassage.is_gold} label={inspectedPassage.is_gold ? 'Gold evidence' : 'Non-gold'} />
                        </div>
                        <p className="mt-2 leading-relaxed text-[var(--ink-2)]">
                          {inspectedPassage.snippet ?? `Passage text hidden per ${detail.dataset} licence.`}
                        </p>
                        {inspectedPassage.matched_terms.length > 0 && (
                          <div className="mt-2 flex flex-wrap gap-1">
                            {inspectedPassage.matched_terms.map((t) => (
                              <span key={t} className="border border-[var(--pen-dense)] px-1.5 py-0.5 font-mono-tech text-[10px] text-[var(--pen-dense)]">
                                {t}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {/* ==================== F11: LOUPE COMPARE ==================== */}
                {viewTab === 'loupe' && (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tech text-xs">
                      <div className="flex items-center gap-2">
                        <label htmlFor="loupe-a" className="text-[var(--ink-3)]">Left (A):</label>
                        <select
                          id="loupe-a"
                          value={pipeA}
                          onChange={(e) => setPipeA(e.target.value)}
                          className="border border-[var(--rule-strong)] bg-[var(--bg-well)] px-2 py-1 text-xs"
                        >
                          {COMPARE_PIPELINES.map((p) => (
                            <option key={p.id} value={p.id}>{p.label}</option>
                          ))}
                        </select>
                      </div>

                      <div className="flex items-center gap-2">
                        <label htmlFor="loupe-split" className="text-[var(--ink-3)]">Divider ({loupeSplit}%):</label>
                        <input
                          id="loupe-split"
                          type="range"
                          min={20}
                          max={80}
                          step={5}
                          value={loupeSplit}
                          onChange={(e) => setLoupeSplit(Number(e.target.value))}
                          aria-label="Loupe divider position"
                          className="w-28 cursor-ew-resize accent-[var(--ink-1)]"
                        />
                      </div>

                      <div className="flex items-center gap-2">
                        <label htmlFor="loupe-b" className="text-[var(--ink-3)]">Right (B):</label>
                        <select
                          id="loupe-b"
                          value={pipeB}
                          onChange={(e) => setPipeB(e.target.value)}
                          className="border border-[var(--rule-strong)] bg-[var(--bg-well)] px-2 py-1 text-xs"
                        >
                          {COMPARE_PIPELINES.map((p) => (
                            <option key={p.id} value={p.id}>{p.label}</option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="flex overflow-hidden border border-[var(--rule-strong)]">
                      <div style={{ width: `${loupeSplit}%` }} className="min-w-0 border-r-2 border-[var(--ink-1)] bg-[var(--bg-paper)] p-2.5">
                        <div className="mb-2 font-mono-tech text-[11px] font-semibold uppercase text-[var(--ink-2)]">
                          A · {pipeA} (nDCG {detail.pipelines[pipeA]?.['ndcg@10'].toFixed(3)})
                        </div>
                        <div className="space-y-1.5">
                          {loupeDiff.rowsA.slice(0, 8).map((r) => (
                            <div
                              key={r.doc_id}
                              className={`border p-1.5 font-mono-tech text-[11px] ${
                                r.is_gold ? 'border-[var(--signal-found)] bg-[var(--signal-found-tint)]' : 'border-[var(--rule)] bg-[var(--bg-panel)]'
                              }`}
                            >
                              <div className="flex justify-between gap-2">
                                <span className="truncate font-semibold">#{r.rank} {r.title}</span>
                                <span className={r.status === 'removed' ? 'text-[var(--signal-lost)]' : 'text-[var(--ink-3)]'}>
                                  {r.status}
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div style={{ width: `${100 - loupeSplit}%` }} className="min-w-0 bg-[var(--bg-well)] p-2.5">
                        <div className="mb-2 font-mono-tech text-[11px] font-semibold uppercase text-[var(--ink-2)]">
                          B · {pipeB} (nDCG {detail.pipelines[pipeB]?.['ndcg@10'].toFixed(3)})
                        </div>
                        <div className="space-y-1.5">
                          {loupeDiff.rowsB.slice(0, 8).map((r) => (
                            <div
                              key={r.doc_id}
                              className={`border p-1.5 font-mono-tech text-[11px] ${
                                r.is_gold ? 'border-[var(--signal-found)] bg-[var(--signal-found-tint)]' : 'border-[var(--rule)] bg-[var(--bg-panel)]'
                              }`}
                            >
                              <div className="flex justify-between gap-2">
                                <span className="truncate font-semibold">#{r.rank} {r.title}</span>
                                <span className={r.status === 'added' ? 'text-[var(--signal-found)]' : 'text-[var(--ink-3)]'}>
                                  {r.status}
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* ==================== F12: LATENCY FLAME VIEW ==================== */}
                {viewTab === 'flame' && (
                  <div className="space-y-3">
                    {!latencyRaw ? (
                      <Skeleton className="h-44 w-full" />
                    ) : (
                      <>
                        <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[11px]">
                          <span className="text-[var(--ink-2)]">{String(latencyRaw.hardware)}</span>
                          <div className="flex items-center gap-2">
                            <span>Zoom window: {Math.round(flameZoom[0] * 100)}%–{Math.round(flameZoom[1] * 100)}%</span>
                            <input
                              type="range"
                              min={0}
                              max={0.7}
                              step={0.05}
                              value={flameZoom[0]}
                              aria-label="Flame timeline zoom start"
                              onChange={(e) => setFlameZoom([Number(e.target.value), Math.max(Number(e.target.value) + 0.25, flameZoom[1])])}
                              className="w-20 accent-[var(--ink-1)]"
                            />
                            <input
                              type="range"
                              min={0.3}
                              max={1}
                              step={0.05}
                              value={flameZoom[1]}
                              aria-label="Flame timeline zoom end"
                              onChange={(e) => setFlameZoom([Math.min(flameZoom[0], Number(e.target.value) - 0.25), Number(e.target.value)])}
                              className="w-20 accent-[var(--ink-1)]"
                            />
                            <Button size="sm" variant="ghost" onClick={() => setFlameZoom([0, 1])}>
                              Reset
                            </Button>
                          </div>
                        </div>

                        {(() => {
                          const pipes = latencyRaw.pipelines as Record<
                            string,
                            { total_ms: number; stages: Array<{ stage: string; label: string; start_ms: number; duration_ms: number; end_ms: number }> }
                          >;
                          const maxTotal = Math.max(...Object.values(pipes).map((p) => p.total_ms), 1);
                          const winStart = flameZoom[0] * maxTotal;
                          const winEnd = flameZoom[1] * maxTotal;
                          const winSpan = Math.max(1, winEnd - winStart);

                          return (
                            <div className="space-y-2.5 border border-[var(--rule)] bg-[var(--bg-paper)] p-3">
                              {Object.entries(pipes).map(([pname, pdata]) => (
                                <div key={pname} className="space-y-1">
                                  <div className="flex justify-between font-mono-tech text-[11px]">
                                    <span className="font-semibold text-[var(--ink-1)]">{pname}</span>
                                    <span className="text-[var(--ink-2)]">{pdata.total_ms.toFixed(1)} ms</span>
                                  </div>
                                  <div className="relative h-7 w-full overflow-hidden border border-[var(--rule)] bg-[var(--bg-well)]">
                                    {pdata.stages.map((st, idx) => {
                                      const leftPct = ((st.start_ms - winStart) / winSpan) * 100;
                                      const widthPct = (st.duration_ms / winSpan) * 100;
                                      if (leftPct + widthPct < 0 || leftPct > 100) return null;
                                      return (
                                        <div
                                          key={idx}
                                          title={`${st.label}: ${st.duration_ms.toFixed(2)} ms`}
                                          style={{
                                            left: `${Math.max(0, leftPct)}%`,
                                            width: `${Math.min(100 - Math.max(0, leftPct), widthPct)}%`,
                                            backgroundColor: STAGE_COLORS[st.stage] || 'var(--ink-2)',
                                          }}
                                          className="absolute top-0 bottom-0 flex items-center overflow-hidden border-r border-[var(--bg-paper)] px-1.5 font-mono-tech text-[10px] text-white"
                                        >
                                          <span className="truncate">
                                            {st.stage} {st.duration_ms.toFixed(1)}ms
                                          </span>
                                        </div>
                                      );
                                    })}
                                  </div>
                                </div>
                              ))}
                            </div>
                          );
                        })()}
                      </>
                    )}
                  </div>
                )}
              </FigureFrame>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

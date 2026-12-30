import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useVirtualizer } from '@tanstack/react-virtual';
import { AnimatePresence, motion, type PanInfo } from 'framer-motion';
import {
  Bookmark,
  BookmarkCheck,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Eye,
  EyeOff,
  MoreHorizontal,
  Search,
  StickyNote,
  Trash2,
} from 'lucide-react';
import { api, type QueryDetail, type QueryListItem } from '../lib/api';
import { useArenaStore } from '../store/useArenaStore';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon, SwapIcon } from '../components/ui/Icon';
import { OriginPopover, PulseConfirm } from '../components/ui/InteractivePrimitives';
import { MaskReveal, MaskedScroller } from '../components/ui/MaskReveal';
import {
  Button,
  Card,
  EmptyState,
  EvidenceBadge,
  Input,
  PillGroup,
  Skeleton,
  StrategyChip,
} from '../components/ui/Primitives';

const FAILURE_OPTIONS = [
  { value: 'all', label: 'All Queries' },
  { value: 'retrieval_miss', label: 'Retrieval Miss' },
  { value: 'ranking_miss', label: 'Ranking Miss' },
  { value: 'multihop_partial', label: 'Multi-Hop Partial' },
  { value: 'chunk_boundary_split', label: 'Chunk Split' },
  { value: 'distractor_error', label: 'Distractor Error' },
  { value: 'success', label: 'Success' },
];

const PIPELINE_COLS: Array<{ id: string; label: string; family: 'lexical' | 'dense' | 'hybrid' | 'reranked' }> = [
  { id: 'bm25_default', label: 'BM25', family: 'lexical' },
  { id: 'dense_bge_small', label: 'BGE Dense', family: 'dense' },
  { id: 'hybrid_zscore_bge', label: 'Hybrid Z-Score', family: 'hybrid' },
  { id: 'hybrid_rrf_bge_rerank', label: 'Hybrid + Rerank', family: 'reranked' },
];

/* -------------------- D3-style SVG Rank Flow Diagram -------------------- */
const RankFlowDiagram: React.FC<{ flow: QueryDetail['rank_flow']; focusStage: string | null }> = ({
  flow,
  focusStage,
}) => {
  const stages = [
    { key: 'bm25_rank', label: 'BM25', stageId: 'bm25_default', x: 65 },
    { key: 'dense_rank', label: 'BGE Dense', stageId: 'dense_bge_small', x: 245 },
    { key: 'fused_rank', label: 'Z-Score Fused', stageId: 'hybrid_zscore_bge', x: 425 },
    { key: 'rerank_rank', label: 'Cross-Encoder', stageId: 'hybrid_rrf_bge_rerank', x: 605 },
  ] as const;

  const yForRank = (rank: number | null) => {
    if (rank === null) return 212; // dropped outside top-100
    const clamped = Math.min(rank, 15);
    return 36 + ((clamped - 1) / 14) * 150;
  };

  const goldCount = flow.filter((f) => f.is_gold).length;

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox="0 0 675 232"
        role="img"
        aria-label={`Rank flow across 4 retrieval stages for ${flow.length} documents (${goldCount} gold evidence documents).`}
        className="h-auto min-w-[540px] w-full"
      >
        {/* Stage vertical guides */}
        {stages.map((st) => {
          const dimmed = focusStage && focusStage !== st.stageId;
          return (
            <g key={st.key} opacity={dimmed ? 0.25 : 1}>
              <line
                x1={st.x}
                y1={24}
                x2={st.x}
                y2={205}
                stroke="var(--border-default)"
                strokeDasharray="3 3"
              />
              <text
                x={st.x}
                y={15}
                textAnchor="middle"
                fill="var(--ink-2)"
                fontSize="11"
                fontWeight="600"
              >
                {st.label}
              </text>
            </g>
          );
        })}

        {/* Top-10 cutoff reference line */}
        <line
          x1={30}
          y1={yForRank(10) + 6}
          x2={645}
          y2={yForRank(10) + 6}
          stroke="var(--ev-missed)"
          strokeOpacity="0.4"
          strokeDasharray="5 4"
        />
        <text x={645} y={yForRank(10) + 3} textAnchor="end" fill="var(--ev-missed)" fontSize="9.5">
          Top-10 Cutoff
        </text>

        {/* Smooth cubic Bezier paths per document */}
        {flow.slice(0, 8).map((doc) => {
          const pts = stages.map((st) => ({
            x: st.x,
            y: yForRank(doc[st.key]),
            rank: doc[st.key],
          }));
          let d = `M ${pts[0].x} ${pts[0].y}`;
          for (let i = 0; i < pts.length - 1; i++) {
            const p0 = pts[i];
            const p1 = pts[i + 1];
            const mx = (p0.x + p1.x) / 2;
            d += ` C ${mx} ${p0.y}, ${mx} ${p1.y}, ${p1.x} ${p1.y}`;
          }
          return (
            <g key={doc.doc_id}>
              <path
                d={d}
                fill="none"
                stroke={doc.is_gold ? 'var(--ev-found)' : 'var(--ink-3)'}
                strokeWidth={doc.is_gold ? 2.6 : 1.15}
                strokeOpacity={doc.is_gold ? 0.95 : 0.35}
                strokeDasharray={doc.is_gold ? undefined : '3 3'}
              />
              {pts.map((pt, idx) => (
                <g key={idx}>
                  <circle
                    cx={pt.x}
                    cy={pt.y}
                    r={doc.is_gold ? 5 : 3}
                    fill={doc.is_gold ? 'var(--ev-found)' : 'var(--bg-surface-3)'}
                    stroke="var(--bg-surface)"
                    strokeWidth="1.5"
                  />
                  {doc.is_gold && (
                    <text
                      x={pt.x}
                      y={pt.y - 8}
                      textAnchor="middle"
                      fill="var(--ev-found)"
                      fontSize="9.5"
                      fontWeight="600"
                    >
                      {pt.rank ? `#${pt.rank}` : 'miss'}
                    </text>
                  )}
                </g>
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
};

/* -------------------- Swipeable Query List Row -------------------- */
const SwipeQueryRow: React.FC<{
  item: QueryListItem;
  selected: boolean;
  bookmarked: boolean;
  onSelect: () => void;
  onBookmark: () => void;
  onAddNote: () => void;
  onDismiss: () => void;
}> = ({ item, selected, bookmarked, onSelect, onBookmark, onAddNote, onDismiss }) => {
  const [pulseKey, setPulseKey] = useState(0);
  const [leftActionsOpen, setLeftActionsOpen] = useState(false);

  const handleDragEnd = (_: MouseEvent | TouchEvent | PointerEvent, info: PanInfo) => {
    if (info.offset.x > 64) {
      setLeftActionsOpen(false);
      onBookmark();
      setPulseKey((k) => k + 1);
    } else if (info.offset.x < -64) {
      setLeftActionsOpen(true);
    } else {
      setLeftActionsOpen(false);
    }
  };

  const hz = item.pipeline_summary?.hybrid_zscore_bge;

  return (
    <div className="relative overflow-hidden rounded-xl">
      {/* Background swipe cues */}
      <div className="pointer-events-none absolute inset-0 flex items-center justify-between px-4 text-xs font-semibold">
        <span className="text-[var(--ev-found)]">Bookmark</span>
        <span className="text-[var(--ev-missed)]">Add note · Dismiss</span>
      </div>

      <motion.div
        drag="x"
        dragConstraints={{ left: -120, right: 0 }}
        dragElastic={0.35}
        onDragEnd={handleDragEnd}
        className={`relative flex items-start justify-between gap-2 rounded-xl p-3 text-left transition-colors ${
          selected
            ? 'bg-[var(--bg-elevated)] border border-[var(--accent)] shadow-[var(--shadow-sm)]'
            : 'bg-[var(--bg-surface)] hover:bg-[var(--bg-surface-2)] alpha-border-subtle'
        }`}
      >
        <div className="min-w-0 flex-1">
          <button
            type="button"
            onClick={onSelect}
            className="w-full text-left cursor-pointer"
          >
            <p className="line-clamp-2 text-xs font-medium text-[var(--ink-1)]">{item.query_label}</p>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px]">
              <span className="rounded-md bg-[var(--bg-surface-2)] px-1.5 py-0.5 font-mono-code tabular-nums text-[var(--ink-2)]">
                nDCG {hz ? hz['ndcg@10'].toFixed(2) : '—'}
              </span>
              <span
                className="rounded-md px-1.5 py-0.5 font-medium"
                style={{
                  backgroundColor:
                    item.primary_failure === 'success' ? 'var(--ev-found-bg)' : 'var(--ev-missed-bg)',
                  color: item.primary_failure === 'success' ? 'var(--ev-found)' : 'var(--ev-missed)',
                }}
              >
                {item.primary_failure.replace(/_/g, ' ')}
              </span>
            </div>
          </button>
          {leftActionsOpen && (
            <div className="mt-2 flex items-center gap-1.5">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onAddNote();
                  setLeftActionsOpen(false);
                }}
                className="rounded-lg bg-[var(--accent-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent)] cursor-pointer"
              >
                Add note
              </button>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onDismiss();
                }}
                className="rounded-lg bg-[var(--ev-missed-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--ev-missed)] cursor-pointer"
              >
                Dismiss
              </button>
            </div>
          )}
        </div>

        <div
          className="flex shrink-0 items-center gap-0.5"
          onPointerDown={(e) => e.stopPropagation()}
        >
          <PulseConfirm pulseKey={pulseKey}>
            <button
              type="button"
              aria-label={bookmarked ? 'Remove bookmark' : 'Bookmark query'}
              onClick={(e) => {
                e.stopPropagation();
                onBookmark();
                setPulseKey((k) => k + 1);
              }}
              className="flex h-9 w-9 items-center justify-center rounded-lg hover:bg-[var(--bg-surface-2)] text-[var(--ink-2)] cursor-pointer"
            >
              <SwapIcon
                icon={bookmarked ? BookmarkCheck : Bookmark}
                iconKey={bookmarked ? 'saved' : 'unsaved'}
                size={16}
                className={bookmarked ? 'text-[var(--ev-found)]' : ''}
              />
            </button>
          </PulseConfirm>
          <button
            type="button"
            aria-label="Add note to notebook"
            onClick={(e) => {
              e.stopPropagation();
              onAddNote();
            }}
            className="flex h-9 w-9 items-center justify-center rounded-lg hover:bg-[var(--bg-surface-2)] text-[var(--ink-3)] hover:text-[var(--ink-1)] cursor-pointer"
          >
            <Icon icon={StickyNote} size={16} />
          </button>
          <button
            type="button"
            aria-label="Dismiss query from list"
            onClick={(e) => {
              e.stopPropagation();
              onDismiss();
            }}
            className="flex h-9 w-9 items-center justify-center rounded-lg hover:bg-[var(--ev-missed-bg)] text-[var(--ink-3)] hover:text-[var(--ev-missed)] cursor-pointer"
          >
            <Icon icon={Trash2} size={16} />
          </button>
        </div>
      </motion.div>
    </div>
  );
};

/* -------------------- Main Query Inspector Screen -------------------- */
export const QueryInspectorScreen: React.FC = () => {
  const inspectorTarget = useArenaStore((s) => s.inspectorTarget);
  const bookmarks = useArenaStore((s) => s.bookmarks);
  const dismissedIds = useArenaStore((s) => s.dismissedIds);
  const toggleBookmark = useArenaStore((s) => s.toggleBookmark);
  const dismissQuery = useArenaStore((s) => s.dismissQuery);
  const pushToast = useArenaStore((s) => s.pushToast);

  const [dataset, setDataset] = useState(inspectorTarget.dataset || 'hotpotqa');
  const [failureFilter, setFailureFilter] = useState(inspectorTarget.failureFilter || 'all');
  const [search, setSearch] = useState('');
  const [selectedQid, setSelectedQid] = useState<string | null>(inspectorTarget.queryId ?? null);
  const [expandedCard, setExpandedCard] = useState<string | null>(null);
  const [stageFocusActive, setStageFocusActive] = useState(false);

  useEffect(() => {
    if (inspectorTarget.dataset) setDataset(inspectorTarget.dataset);
    if (inspectorTarget.failureFilter) setFailureFilter(inspectorTarget.failureFilter);
    if (inspectorTarget.queryId) setSelectedQid(inspectorTarget.queryId);
  }, [inspectorTarget]);

  const { data: listRes, isLoading: listLoading } = useQuery({
    queryKey: ['queries', dataset, failureFilter, search],
    queryFn: () =>
      api.queries(dataset, { page: 1, page_size: 100, failure: failureFilter, search }),
  });

  const visibleItems = useMemo(
    () => (listRes?.items ?? []).filter((it) => !dismissedIds.includes(`${it.dataset}:${it.query_id}`)),
    [listRes, dismissedIds],
  );

  useEffect(() => {
    if (!visibleItems.length) return;
    if (!selectedQid || !visibleItems.some((i) => i.query_id === selectedQid)) {
      setSelectedQid(visibleItems[0].query_id);
    }
  }, [visibleItems, selectedQid]);

  const { data: detail, isLoading: detailLoading } = useQuery({
    queryKey: ['queryDetail', dataset, selectedQid],
    queryFn: () => api.queryDetail(dataset, selectedQid!),
    enabled: Boolean(selectedQid),
  });

  // Virtualizer for smooth scrolling over large query lists
  const listParentRef = useRef<HTMLDivElement | null>(null);
  const rowVirtualizer = useVirtualizer({
    count: visibleItems.length,
    getScrollElement: () => listParentRef.current,
    estimateSize: () => 92,
    overscan: 6,
  });

  // Determine failing pipeline column for Stage-the-Focus
  const failingStageCol = useMemo(() => {
    if (!stageFocusActive || !detail) return null;
    for (const col of PIPELINE_COLS) {
      const cat = detail.pipelines[col.id]?.failure_category;
      if (cat && cat !== 'success') return col.id;
    }
    return 'hybrid_zscore_bge';
  }, [stageFocusActive, detail]);

  useEffect(() => {
    if (!stageFocusActive) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setStageFocusActive(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [stageFocusActive]);

  const exportQueryJson = () => {
    if (!detail) return;
    const blob = new Blob([JSON.stringify(detail, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ragarena-${detail.dataset}-${detail.query_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
    pushToast('Exported query JSON', 'success');
  };

  return (
    <div className="space-y-5 pb-10">
      <MaskReveal>
        <div className="flex flex-col justify-between gap-3 md:flex-row md:items-end">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
              Per-Query Forensic Inspector
            </p>
            <DecodeText
              as="h1"
              text="Query Inspector"
              durationMs={700}
              className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
            />
            <p className="mt-1 text-sm text-[var(--ink-2)]">
              Trace how gold evidence moves from BM25 to dense, hybrid fusion, and reranking. Swipe cards to bookmark or dismiss.
            </p>
          </div>
          <PillGroup
            layoutId="inspector-ds-pill"
            ariaLabel="Inspector dataset"
            value={dataset}
            onChange={(d) => {
              setDataset(d);
              setSelectedQid(null);
              setStageFocusActive(false);
            }}
            options={[
              { value: 'hotpotqa', label: 'HotpotQA (CC)' },
              { value: 'qasper', label: 'Qasper (CC)' },
              { value: 'scifact', label: 'SciFact' },
              { value: 'fiqa', label: 'FiQA' },
              { value: 'nfcorpus', label: 'NFCorpus' },
            ]}
          />
        </div>
      </MaskReveal>

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left Virtualized Query List */}
        <Card
          padding="sm"
          className={`flex min-w-0 flex-col gap-3 lg:col-span-4 transition-all duration-300 ${
            stageFocusActive ? 'opacity-25 blur-[3px] pointer-events-none' : ''
          }`}
        >
          <div className="relative">
            <Icon
              icon={Search}
              size={16}
              className="pointer-events-none absolute top-1/2 left-3.5 -translate-y-1/2 text-[var(--ink-3)]"
            />
            <Input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter query text or ID…"
              className="pl-10"
              aria-label="Search queries"
            />
          </div>

          <div className="flex flex-wrap gap-1">
            {FAILURE_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setFailureFilter(opt.value)}
                className={`rounded-lg px-2 py-1 text-[11px] font-medium cursor-pointer ${
                  failureFilter === opt.value
                    ? 'bg-[var(--accent)] text-[var(--accent-ink)]'
                    : 'bg-[var(--bg-surface-2)] text-[var(--ink-2)] hover:bg-[var(--bg-surface-3)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="text-[11px] text-[var(--ink-3)]">
            Showing <strong className="text-[var(--ink-1)] tabular-nums">{visibleItems.length}</strong> queries · swipe right to bookmark
          </div>

          {listLoading ? (
            <div className="space-y-2">
              {Array.from({ length: 6 }).map((_, i) => (
                <Skeleton key={i} className="h-20 rounded-xl" />
              ))}
            </div>
          ) : visibleItems.length === 0 ? (
            <EmptyState
              title="No matching queries"
              description="Try clearing the failure filter or switching datasets."
              actionLabel="Reset filters"
              onAction={() => {
                setFailureFilter('all');
                setSearch('');
              }}
            />
          ) : (
            <div
              ref={listParentRef}
              className="h-[580px] overflow-y-auto masked-scroll-y pr-1"
            >
              <div
                style={{ height: `${rowVirtualizer.getTotalSize()}px`, position: 'relative', width: '100%' }}
              >
                {rowVirtualizer.getVirtualItems().map((vRow) => {
                  const item = visibleItems[vRow.index];
                  const id = `${item.dataset}:${item.query_id}`;
                  const isSaved = bookmarks.some((b) => b.id === id);
                  return (
                    <div
                      key={id}
                      style={{
                        position: 'absolute',
                        top: 0,
                        left: 0,
                        width: '100%',
                        transform: `translateY(${vRow.start}px)`,
                        paddingBottom: '8px',
                      }}
                    >
                      <SwipeQueryRow
                        item={item}
                        selected={item.query_id === selectedQid}
                        bookmarked={isSaved}
                        onSelect={() => {
                          setSelectedQid(item.query_id);
                          setExpandedCard(null);
                        }}
                        onBookmark={() => {
                          const added = toggleBookmark({
                            dataset: item.dataset,
                            query_id: item.query_id,
                            query_label: item.query_label,
                            primary_failure: item.primary_failure,
                            note: '',
                          });
                          pushToast(added ? 'Saved to Notebook' : 'Removed from Notebook', 'success');
                        }}
                        onAddNote={() => {
                          if (!isSaved) {
                            toggleBookmark({
                              dataset: item.dataset,
                              query_id: item.query_id,
                              query_label: item.query_label,
                              primary_failure: item.primary_failure,
                              note: `Investigating ${item.primary_failure.replace(/_/g, ' ')} on ${item.dataset}`,
                            });
                          }
                          pushToast('Saved query with note — view in Notebook', 'success');
                        }}
                        onDismiss={() => {
                          dismissQuery(id);
                          pushToast('Query dismissed from session view');
                        }}
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </Card>

        {/* Right Forensic Detail Panel */}
        <div className="min-w-0 space-y-4 lg:col-span-8">
          {detailLoading || !detail ? (
            <Card className="space-y-4">
              <Skeleton className="h-8 w-2/3" />
              <Skeleton className="h-44 w-full" />
              <Skeleton className="h-64 w-full" />
            </Card>
          ) : (
            <>
              {/* Query Header + Stage the Focus + Origin-Aware Actions */}
              <Card
                className={`transition-all duration-300 ${
                  stageFocusActive ? 'ring-2 ring-[var(--ev-missed)]' : ''
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--ink-3)]">
                      <span className="font-mono-code uppercase">{detail.dataset}</span>
                      <span>·</span>
                      <span className="font-mono-code">{detail.query_id}</span>
                      <EvidenceBadge
                        found={detail.primary_failure === 'success'}
                        label={detail.primary_failure.replace(/_/g, ' ')}
                      />
                    </div>
                    <h2 className="mt-2 text-base font-semibold text-[var(--ink-1)] md:text-lg">
                      {detail.query_label}
                    </h2>
                    {detail.answers.length > 0 && (
                      <p className="mt-1.5 text-xs text-[var(--ink-2)]">
                        Gold answer:{' '}
                        <span className="rounded-md bg-[var(--ev-found-bg)] px-2 py-0.5 font-medium text-[var(--ev-found)]">
                          {detail.answers[0]}
                        </span>
                      </p>
                    )}
                    {!detail.text_redistributable && (
                      <p className="mt-1.5 text-xs text-[var(--ink-3)]">
                        Text hidden in Demo Pack per {detail.dataset} licence. Scores, ranks & gold evidence flags are 100% live.
                      </p>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      variant={stageFocusActive ? 'danger' : 'secondary'}
                      onClick={() => setStageFocusActive((v) => !v)}
                      data-testid="stage-focus-btn"
                    >
                      <SwapIcon icon={stageFocusActive ? EyeOff : Eye} iconKey={String(stageFocusActive)} size={16} />
                      <span>{stageFocusActive ? 'Exit focus (Esc)' : 'Inspect failure'}</span>
                    </Button>

                    <OriginPopover
                      align="right"
                      widthClass="w-56"
                      trigger={({ onClick, ref }) => (
                        <Button ref={ref} size="sm" variant="secondary" onClick={onClick} aria-label="Query actions">
                          <Icon icon={MoreHorizontal} size={16} />
                        </Button>
                      )}
                    >
                      {(close) => (
                        <div className="space-y-1 text-xs">
                          <button
                            type="button"
                            onClick={() => {
                              void navigator.clipboard?.writeText(
                                `${window.location.origin}/inspector?dataset=${detail.dataset}&q=${detail.query_id}`,
                              );
                              pushToast('Copied query link', 'success');
                              close();
                            }}
                            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 hover:bg-[var(--bg-surface-2)] cursor-pointer"
                          >
                            <Icon icon={Copy} size={16} />
                            <span>Copy query link</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              exportQueryJson();
                              close();
                            }}
                            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 hover:bg-[var(--bg-surface-2)] cursor-pointer"
                          >
                            <Icon icon={Download} size={16} />
                            <span>Export JSON</span>
                          </button>
                        </div>
                      )}
                    </OriginPopover>
                  </div>
                </div>
              </Card>

              {/* Rank-Flow Diagram */}
              <Card
                className={`transition-all duration-300 ${
                  stageFocusActive ? 'bg-[var(--bg-elevated)] shadow-[var(--shadow-lg)]' : ''
                }`}
              >
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-sm font-semibold">Stage-by-Stage Evidence Rank Flow</h3>
                  <span className="text-[11px] text-[var(--ink-3)]">
                    Solid green = gold evidence · Dashed = non-gold distractors
                  </span>
                </div>
                <RankFlowDiagram flow={detail.rank_flow} focusStage={failingStageCol} />
              </Card>

              {/* Per-Pipeline Retrieved Columns (Expand the same element on chunk click) */}
              <div className="grid gap-3 md:grid-cols-2">
                {PIPELINE_COLS.map((col) => {
                  const pdata = detail.pipelines[col.id];
                  if (!pdata) return null;
                  const dimmed = stageFocusActive && failingStageCol !== col.id;
                  const highlighted = stageFocusActive && failingStageCol === col.id;

                  return (
                    <Card
                      key={col.id}
                      padding="sm"
                      className={`transition-all duration-300 ${
                        dimmed
                          ? 'opacity-20 blur-[3px] scale-[0.98]'
                          : highlighted
                            ? 'ring-2 ring-[var(--ev-missed)] bg-[var(--bg-elevated)] shadow-[var(--shadow-lg)]'
                            : ''
                      }`}
                    >
                      <div className="mb-2.5 flex items-center justify-between gap-2">
                        <StrategyChip family={col.family} label={col.label} />
                        <div className="flex items-center gap-2 font-mono-code text-xs tabular-nums">
                          <span>nDCG {pdata['ndcg@10'].toFixed(3)}</span>
                          <span className="text-[var(--ink-3)]">
                            hits {pdata['gold_hits@10']}/{detail.n_gold}
                          </span>
                        </div>
                      </div>

                      <MaskedScroller className="max-h-72 space-y-2 pr-1">
                        {pdata.top10.slice(0, 6).map((hit) => {
                          const cardKey = `${col.id}:${hit.doc_id}`;
                          const isExp = expandedCard === cardKey;
                          return (
                            <motion.div
                              key={cardKey}
                              layout
                              onClick={() => setExpandedCard(isExp ? null : cardKey)}
                              role="button"
                              tabIndex={0}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault();
                                  setExpandedCard(isExp ? null : cardKey);
                                }
                              }}
                              className={`rounded-xl p-2.5 text-xs transition-colors cursor-pointer ${
                                hit.is_gold
                                  ? 'bg-[var(--ev-found-bg)] border border-[var(--ev-found-border)]'
                                  : 'bg-[var(--bg-surface-2)] alpha-border-subtle hover:bg-[var(--bg-surface-3)]'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="truncate font-medium text-[var(--ink-1)]">
                                  #{hit.rank} · {hit.title}
                                </span>
                                <div className="flex shrink-0 items-center gap-1.5 font-mono-code text-[11px] tabular-nums text-[var(--ink-2)]">
                                  <span>{hit.score.toFixed(3)}</span>
                                  <SwapIcon icon={isExp ? ChevronUp : ChevronDown} iconKey={String(isExp)} size={16} />
                                </div>
                              </div>

                              <AnimatePresence>
                                {isExp && (
                                  <motion.div
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: 1 }}
                                    exit={{ opacity: 0 }}
                                    className="mt-2 space-y-2 border-t border-[var(--border-subtle)] pt-2"
                                  >
                                    <div className="flex flex-wrap items-center gap-1.5">
                                      <EvidenceBadge found={hit.is_gold} label={hit.is_gold ? 'Gold evidence' : 'Distractor'} />
                                      <span className="font-mono-code text-[10px] text-[var(--ink-3)]">
                                        {hit.doc_id} · {hit.n_tokens} tok
                                      </span>
                                    </div>
                                    {hit.snippet ? (
                                      <p className="leading-relaxed text-[var(--ink-2)]">{hit.snippet}</p>
                                    ) : (
                                      <p className="italic text-[var(--ink-3)]">
                                        Passage text omitted per {detail.dataset} licence.
                                      </p>
                                    )}
                                    {hit.matched_terms.length > 0 && (
                                      <div className="flex flex-wrap gap-1">
                                        {hit.matched_terms.map((t) => (
                                          <span
                                            key={t}
                                            className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 font-mono-code text-[10px] text-[var(--accent)]"
                                          >
                                            {t}
                                          </span>
                                        ))}
                                      </div>
                                    )}
                                  </motion.div>
                                )}
                              </AnimatePresence>
                            </motion.div>
                          );
                        })}
                      </MaskedScroller>
                    </Card>
                  );
                })}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

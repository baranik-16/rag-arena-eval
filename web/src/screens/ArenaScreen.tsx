import React, { useEffect, useMemo, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { ArrowRight, PushPin } from '@phosphor-icons/react';
import { api, type LeaderboardRow, type StrategyFamily } from '../lib/api';
import { STRATEGY_META } from '../lib/strategyMeta';
import { useArenaStore } from '../store/useArenaStore';
import { matchesPipelineFilter, useCrossfilterStore } from '../store/useCrossfilterStore';
import { ChartWithTableToggle, TickAxisX, TickAxisY } from '../components/schematic/ChartKit';
import {
  Button,
  FigureFrame,
  MarkerGlyph,
  MetricValue,
  SegmentedControl,
  Sidenote,
  Skeleton,
  StrategyGlyph,
  UncertaintyLegend,
} from '../components/schematic/SchematicPrimitives';

interface ConstellationPoint {
  pipeline: string;
  family: StrategyFamily;
  'ndcg@10': number;
  latency_p95_ms: number;
  is_pareto: boolean;
  x: number;
  y: number;
  neighbors: Array<{ pipeline: string; distance: number }>;
  top_wins_vs_bm25: Array<{ dataset: string; query_id: string; delta: number; score: number }>;
  top_losses_vs_bm25: Array<{ dataset: string; query_id: string; delta: number; score: number }>;
}

interface RailEntry {
  chunker: string;
  retriever: string;
  fusion: string;
  reranker: string;
  top_k: number;
  pipeline: string;
  scope: string;
  'ndcg@10': number;
  'recall@10': number;
  ci_low?: number;
  ci_high?: number;
  latency_p95_ms: number;
  cost_usd_per_10k: number;
  is_pareto: boolean;
}

export const ArenaScreen: React.FC = () => {
  const dataset = useArenaStore((s) => s.arenaDataset);
  const metric = useArenaStore((s) => s.arenaMetric);
  const comparePair = useArenaStore((s) => s.arenaComparePair);
  const setArenaParams = useArenaStore((s) => s.setArenaParams);
  const openInInspector = useArenaStore((s) => s.openInInspector);
  const pinBoardCard = useArenaStore((s) => s.pinBoardCard);
  const pushToast = useArenaStore((s) => s.pushToast);

  const families = useCrossfilterStore((s) => s.families);
  const latencyRange = useCrossfilterStore((s) => s.latencyRange);
  const ndcgRange = useCrossfilterStore((s) => s.ndcgRange);
  const toggleFamily = useCrossfilterStore((s) => s.toggleFamily);

  const [tab, setTab] = useState<'leaderboard' | 'constellation' | 'rail'>('leaderboard');
  const [focusIdx, setFocusIdx] = useState(0);
  const [peekOpen, setPeekOpen] = useState(false);

  // Constellation state
  const [hoverPipe, setHoverPipe] = useState<string | null>(null);
  const [selectedConstelPipe, setSelectedConstelPipe] = useState<string>('hybrid_zscore_bge');

  // Rail builder state (F10)
  const [railChunker, setRailChunker] = useState('none');
  const [railRetriever, setRailRetriever] = useState('bm25+bge');
  const [railFusion, setRailFusion] = useState('zscore');
  const [railReranker, setRailReranker] = useState('none');

  const { data, isLoading } = useQuery({
    queryKey: ['leaderboard', dataset, metric],
    queryFn: () => api.leaderboard(dataset, metric),
  });
  const { data: constelRaw } = useQuery({
    queryKey: ['constellation'],
    queryFn: api.constellation,
    enabled: tab === 'constellation',
  });
  const { data: railRaw } = useQuery({
    queryKey: ['railGrid'],
    queryFn: api.railGrid,
    enabled: tab === 'rail',
  });

  const liveRunMutation = useMutation({
    mutationFn: () =>
      api.liveRetrieve({
        dataset: 'hotpotqa',
        query: 'What Polish pioneer in watchmaking was an associate of Wincenty Gostkowski?',
        strategy: railRetriever === 'bm25' ? 'bm25_default' : railRetriever === 'bge_small' ? 'dense_bge_small' : 'hybrid_zscore_bge',
        top_k: 5,
      }),
  });

  const allRows = useMemo(() => data?.rows ?? [], [data]);
  const rows = useMemo(
    () => allRows.filter((r) => matchesPipelineFilter(r, { families, latencyRange, ndcgRange })),
    [allRows, families, latencyRange, ndcgRange],
  );

  // F2 Keyboard Navigation: j/k list movement, Space anchored peek, 1-9 pipeline select
  useEffect(() => {
    if (tab !== 'leaderboard') return;
    const isInput = (t: EventTarget | null) =>
      t instanceof HTMLElement && ['input', 'textarea', 'select'].includes(t.tagName.toLowerCase());

    const onKey = (e: KeyboardEvent) => {
      if (isInput(e.target) || useArenaStore.getState().paletteOpen) return;
      if (e.key === 'j') {
        e.preventDefault();
        setFocusIdx((i) => Math.min(Math.max(0, rows.length - 1), i + 1));
      } else if (e.key === 'k') {
        e.preventDefault();
        setFocusIdx((i) => Math.max(0, i - 1));
      } else if (e.key === ' ') {
        e.preventDefault();
        setPeekOpen((v) => !v);
      } else if (e.key === 'Escape' && peekOpen) {
        setPeekOpen(false);
      } else if (/^[1-9]$/.test(e.key)) {
        const target = rows[Number(e.key) - 1];
        if (target) {
          const cur = useArenaStore.getState().arenaComparePair;
          const next = cur.includes(target.pipeline)
            ? cur.filter((id) => id !== target.pipeline)
            : cur.length >= 2
              ? [cur[1], target.pipeline]
              : [...cur, target.pipeline];
          setArenaParams({ comparePair: next });
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tab, rows, peekOpen, setArenaParams]);

  const focusedRow: LeaderboardRow | undefined = rows[Math.min(focusIdx, Math.max(0, rows.length - 1))];
  const comparedRows = useMemo(
    () => comparePair.map((id) => allRows.find((r) => r.pipeline === id)).filter((r): r is LeaderboardRow => Boolean(r)),
    [comparePair, allRows],
  );

  // Constellation data
  const constelPoints = useMemo(
    () => ((constelRaw?.points as ConstellationPoint[] | undefined) ?? []),
    [constelRaw],
  );
  const selectedConstel = useMemo(
    () => constelPoints.find((p) => p.pipeline === selectedConstelPipe) ?? constelPoints[0],
    [constelPoints, selectedConstelPipe],
  );

  // Rail builder lookup (F10)
  const railEntries = useMemo(
    () => ((railRaw?.evaluated as RailEntry[] | undefined) ?? []),
    [railRaw],
  );
  const railMatch = useMemo(
    () =>
      railEntries.find(
        (e) =>
          e.chunker === railChunker &&
          e.retriever === railRetriever &&
          e.fusion === railFusion &&
          e.reranker === railReranker,
      ) ?? null,
    [railEntries, railChunker, railRetriever, railFusion, railReranker],
  );

  return (
    <div className="space-y-5 pb-10">
      <header className="flex flex-col justify-between gap-3 border-b border-[var(--rule-strong)] pb-4 md:flex-row md:items-end">
        <div>
          <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
            Arena · Uncertainty Typography (F7) · Constellation (F9) · Rail Builder (F10)
          </p>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Pipeline Arena</h1>
        </div>
        <SegmentedControl
          ariaLabel="Arena view mode"
          value={tab}
          onChange={setTab}
          options={[
            { value: 'leaderboard', label: 'Leaderboard' },
            { value: 'constellation', label: 'Constellation (F9)' },
            { value: 'rail', label: 'Rail Builder (F10)' },
          ]}
        />
      </header>

      {/* ==================== TAB 1: LEADERBOARD ==================== */}
      {tab === 'leaderboard' && (
        <FigureFrame
          figNumber="FIG. 2.1"
          title={`Ranked Pipelines — ${dataset.toUpperCase()} by ${metric}`}
          caption="Use j/k to step rows, Space to toggle the anchored peek panel, and keys 1–9 to pair two pipelines for comparison. Click a strategy chip to crossfilter all views."
          sidenote={
            <Sidenote index="1" title="Keyboard">
              <div className="space-y-1 font-mono-tech text-[11px]">
                <div><kbd className="kbd-key">j</kbd> / <kbd className="kbd-key">k</kbd> move row</div>
                <div><kbd className="kbd-key">Space</kbd> peek row details</div>
                <div><kbd className="kbd-key">1</kbd>–<kbd className="kbd-key">9</kbd> select compare pair</div>
              </div>
            </Sidenote>
          }
          actions={
            <div className="flex flex-wrap items-center gap-2">
              <SegmentedControl
                ariaLabel="Dataset"
                value={dataset}
                onChange={(d) => setArenaParams({ dataset: d })}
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
                ariaLabel="Ranking metric"
                value={metric}
                onChange={(m) => setArenaParams({ metric: m })}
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

          {/* Paired comparison strip when 2 pipelines are selected */}
          {comparedRows.length === 2 && (
            <div className="mb-3 border border-[var(--ink-1)] bg-[var(--bg-well)] p-3 text-xs">
              <div className="mb-2 flex items-center justify-between font-mono-tech">
                <span className="font-semibold uppercase">Pairwise Comparison ({dataset})</span>
                <Button size="sm" variant="ghost" onClick={() => setArenaParams({ comparePair: [] })}>
                  Clear pair
                </Button>
              </div>
              <div className="grid gap-3 md:grid-cols-2">
                {comparedRows.map((r, i) => {
                  const other = comparedRows[1 - i];
                  const dNdcg = r['ndcg@10'] - other['ndcg@10'];
                  const dLat = r.latency_p95_ms - other.latency_p95_ms;
                  return (
                    <div key={r.pipeline} className="border border-[var(--rule)] bg-[var(--bg-panel)] p-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <strong className="text-[var(--ink-1)]">{r.display_name}</strong>
                        <StrategyGlyph family={r.family} />
                      </div>
                      <div className="mt-2 flex flex-wrap gap-4 font-mono-tech text-[11px]">
                        <span>
                          nDCG@10: <strong>{r['ndcg@10'].toFixed(4)}</strong> ({dNdcg >= 0 ? '+' : ''}{dNdcg.toFixed(4)})
                        </span>
                        <span>
                          p95: <strong>{r.latency_p95_ms.toFixed(1)}ms</strong> ({dLat >= 0 ? '+' : ''}{dLat.toFixed(1)})
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {isLoading ? (
            <Skeleton className="h-72 w-full" />
          ) : (
            <div className="grid gap-4 xl:grid-cols-12">
              <div className={`overflow-x-auto ${peekOpen && focusedRow ? 'xl:col-span-8' : 'xl:col-span-12'}`}>
                <table className="w-full border-collapse text-left text-xs" aria-label={`Arena leaderboard for ${dataset}`}>
                  <thead>
                    <tr className="border-b border-[var(--rule-strong)] font-mono-tech text-[11px] text-[var(--ink-3)]">
                      <th className="py-2 pr-2">#</th>
                      <th className="py-2 pr-3">Pipeline</th>
                      <th className="py-2 pr-3">Family (click filters)</th>
                      <th className="py-2 pr-3">nDCG@10 (95% CI)</th>
                      <th className="py-2 pr-3">Recall@10</th>
                      <th className="py-2 pr-3">p95 ms</th>
                      <th className="py-2 pr-3">Cost/10k</th>
                      <th className="py-2">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, idx) => {
                      const isFocused = idx === focusIdx;
                      const isCmp = comparePair.includes(r.pipeline);
                      return (
                        <tr
                          key={r.pipeline}
                          onClick={() => setFocusIdx(idx)}
                          className={`border-b border-[var(--rule)] cursor-pointer ${
                            isFocused
                              ? 'bg-[var(--bg-well)] outline outline-1 outline-[var(--ink-1)]'
                              : 'hover:bg-[var(--bg-hover)]'
                          }`}
                        >
                          <td className="py-2 pr-2 font-mono-tech font-semibold">{r.rank}</td>
                          <td className="py-2 pr-3">
                            <span className="font-medium text-[var(--ink-1)]">{r.display_name}</span>
                            {r.is_pareto && (
                              <span className="ml-1.5 border border-[var(--signal-found)] px-1 font-mono-tech text-[9px] text-[var(--signal-found)]">
                                PARETO
                              </span>
                            )}
                          </td>
                          <td className="py-2 pr-3">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                toggleFamily(r.family, 'arena');
                              }}
                              title="Toggle family crossfilter"
                              className="cursor-pointer"
                            >
                              <StrategyGlyph family={r.family} />
                            </button>
                          </td>
                          <td className="py-2 pr-3">
                            <MetricValue value={r['ndcg@10']} ciLow={r.ci_low} ciHigh={r.ci_high} />
                          </td>
                          <td className="py-2 pr-3 font-mono-tech">
                            {r['recall@10'] != null ? r['recall@10'].toFixed(4) : '—'}
                          </td>
                          <td className="py-2 pr-3 font-mono-tech">{r.latency_p95_ms.toFixed(1)}</td>
                          <td className="py-2 pr-3 font-mono-tech">${r.cost_usd_per_10k.toFixed(4)}</td>
                          <td className="py-2">
                            <div className="flex items-center gap-1">
                              <Button
                                size="sm"
                                variant={isCmp ? 'primary' : 'secondary'}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  const next = isCmp
                                    ? comparePair.filter((id) => id !== r.pipeline)
                                    : comparePair.length >= 2
                                      ? [comparePair[1], r.pipeline]
                                      : [...comparePair, r.pipeline];
                                  setArenaParams({ comparePair: next });
                                }}
                              >
                                {isCmp ? 'Paired' : 'Compare'}
                              </Button>
                              <button
                                type="button"
                                aria-label={`Pin ${r.display_name} to Investigation Board`}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  const added = pinBoardCard({
                                    id: `pipe:${r.pipeline}`,
                                    kind: 'pipeline',
                                    title: r.display_name,
                                    subtitle: `${r.family.toUpperCase()} · nDCG ${r['ndcg@10'].toFixed(4)} · ${r.latency_p95_ms.toFixed(1)}ms`,
                                    refId: r.pipeline,
                                    note: '',
                                  });
                                  pushToast(added ? 'Pinned pipeline to Investigation Board' : 'Unpinned from Board', {
                                    tone: 'found',
                                  });
                                }}
                                className="flex h-8 w-8 items-center justify-center border border-[var(--rule)] bg-[var(--bg-panel)] text-[var(--ink-2)] hover:text-[var(--ink-1)] cursor-pointer"
                              >
                                <PushPin size={13} />
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Anchored Peek Panel (Space key) */}
              {peekOpen && focusedRow && (
                <aside
                  aria-label="Focused pipeline peek panel"
                  className="border border-[var(--ink-1)] bg-[var(--bg-well)] p-3.5 text-xs xl:col-span-4"
                >
                  <div className="flex items-center justify-between border-b border-[var(--rule)] pb-2">
                    <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Peek Panel (Space)</span>
                    <button
                      type="button"
                      onClick={() => setPeekOpen(false)}
                      className="font-mono-tech text-[10px] underline cursor-pointer"
                    >
                      Close
                    </button>
                  </div>
                  <h3 className="mt-2 font-display text-base font-bold">{focusedRow.display_name}</h3>
                  <div className="mt-1">
                    <StrategyGlyph family={focusedRow.family} />
                  </div>
                  <dl className="mt-3 space-y-1.5 font-mono-tech">
                    <div className="flex justify-between">
                      <dt className="text-[var(--ink-3)]">nDCG@10</dt>
                      <dd className="font-semibold">{focusedRow['ndcg@10'].toFixed(4)}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-[var(--ink-3)]">MRR@10</dt>
                      <dd>{focusedRow['mrr@10'] != null ? focusedRow['mrr@10'].toFixed(4) : '—'}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-[var(--ink-3)]">Recall@100</dt>
                      <dd>{focusedRow['recall@100'] != null ? focusedRow['recall@100'].toFixed(4) : '—'}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-[var(--ink-3)]">Latency p50 / p95</dt>
                      <dd>{focusedRow.latency_p50_ms.toFixed(1)} / {focusedRow.latency_p95_ms.toFixed(1)} ms</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-[var(--ink-3)]">Cost / 10k queries</dt>
                      <dd>${focusedRow.cost_usd_per_10k.toFixed(4)}</dd>
                    </div>
                  </dl>
                </aside>
              )}
            </div>
          )}
        </FigureFrame>
      )}

      {/* ==================== TAB 2: F9 PIPELINE CONSTELLATION ==================== */}
      {tab === 'constellation' && (
        <FigureFrame
          figNumber="FIG. 2.2"
          title="Pipeline Constellation (Classical MDS over 3,643 Test Queries)"
          caption="Each point represents one pipeline's 3,643-dimensional per-query nDCG@10 vector projected via seeded classical MDS. Axes carry no intrinsic meaning; closer pipelines succeed and fail on the same queries."
          sidenote={
            <Sidenote index="2" title="Reading Links">
              Hover a point to draw edges to its 3 nearest neighbours. Click any point to inspect its largest win and loss queries versus BM25.
            </Sidenote>
          }
        >
          {constelPoints.length === 0 ? (
            <Skeleton className="h-72 w-full" />
          ) : (
            <div className="grid gap-4 lg:grid-cols-12">
              <div className="lg:col-span-8">
                <ChartWithTableToggle
                  ariaLabel="Pipeline Constellation MDS map of 20 pipelines across 3,643 test queries"
                  plot={
                    <div className="w-full overflow-x-auto border border-[var(--rule)] bg-[var(--bg-paper)]">
                      <svg viewBox="0 0 600 340" className="block h-auto min-w-[440px] w-full">
                        {(() => {
                          const pad = { top: 22, right: 24, bottom: 40, left: 48 };
                          const pw = 600 - pad.left - pad.right;
                          const ph = 340 - pad.top - pad.bottom;
                          const sx = (v: number) => pad.left + ((v + 1.15) / 2.3) * pw;
                          const sy = (v: number) => pad.top + ph - ((v + 1.15) / 2.3) * ph;
                          const active = constelPoints.find((p) => p.pipeline === (hoverPipe ?? selectedConstelPipe));

                          return (
                            <>
                              {/* Nearest-neighbour dashed edges */}
                              {active &&
                                active.neighbors.map((nb) => {
                                  const target = constelPoints.find((p) => p.pipeline === nb.pipeline);
                                  if (!target) return null;
                                  return (
                                    <g key={nb.pipeline}>
                                      <line
                                        x1={sx(active.x)}
                                        y1={sy(active.y)}
                                        x2={sx(target.x)}
                                        y2={sy(target.y)}
                                        stroke="var(--ink-2)"
                                        strokeWidth={1.2}
                                        strokeDasharray="3 2"
                                      />
                                    </g>
                                  );
                                })}

                              {/* Pipeline nodes */}
                              {constelPoints.map((pt) => {
                                const spec = STRATEGY_META[pt.family] || STRATEGY_META.hybrid;
                                const isSel = pt.pipeline === selectedConstel?.pipeline;
                                return (
                                  <g
                                    key={pt.pipeline}
                                    transform={`translate(${sx(pt.x)}, ${sy(pt.y)})`}
                                    className="cursor-pointer"
                                    onMouseEnter={() => setHoverPipe(pt.pipeline)}
                                    onMouseLeave={() => setHoverPipe(null)}
                                    onClick={() => setSelectedConstelPipe(pt.pipeline)}
                                  >
                                    {isSel && (
                                      <circle r={11} fill="none" stroke="var(--ink-1)" strokeWidth={1.4} strokeDasharray="2 2" />
                                    )}
                                    <circle r={6} fill={spec.penVar} stroke="var(--bg-paper)" strokeWidth={1.2} />
                                    <text
                                      x={9}
                                      y={3}
                                      fill="var(--ink-2)"
                                      fontFamily="var(--font-mono)"
                                      fontSize={9}
                                    >
                                      {pt.pipeline.replace('hybrid_', 'hyb_')}
                                    </text>
                                  </g>
                                );
                              })}

                              <TickAxisX
                                ticks={[{ pos: sx(-1), label: '-1' }, { pos: sx(0), label: '0' }, { pos: sx(1), label: '+1' }]}
                                y={pad.top + ph}
                                xStart={pad.left}
                                xEnd={pad.left + pw}
                                axisLabel="MDS dim 1 (no intrinsic meaning)"
                              />
                              <TickAxisY
                                ticks={[{ pos: sy(-1), label: '-1' }, { pos: sy(0), label: '0' }, { pos: sy(1), label: '+1' }]}
                                x={pad.left}
                                yStart={pad.top}
                                yEnd={pad.top + ph}
                                axisLabel="MDS dim 2"
                              />
                            </>
                          );
                        })()}
                      </svg>
                    </div>
                  }
                  table={
                    <table className="w-full border-collapse text-left font-mono-tech text-xs">
                      <thead>
                        <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                          <th className="py-1.5 pr-3">Pipeline</th>
                          <th className="py-1.5 pr-3">Family</th>
                          <th className="py-1.5 pr-3">nDCG@10</th>
                          <th className="py-1.5">Nearest Neighbour</th>
                        </tr>
                      </thead>
                      <tbody>
                        {constelPoints.map((pt) => (
                          <tr key={pt.pipeline} className="border-b border-[var(--rule)]">
                            <td className="py-1.5 pr-3 font-medium">{pt.pipeline}</td>
                            <td className="py-1.5 pr-3">{pt.family}</td>
                            <td className="py-1.5 pr-3">{pt['ndcg@10'].toFixed(4)}</td>
                            <td className="py-1.5">{pt.neighbors[0]?.pipeline} (d={pt.neighbors[0]?.distance})</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  }
                />
              </div>

              {/* Selected Pipeline Win / Loss Query Breakdown */}
              {selectedConstel && (
                <div className="space-y-3 border border-[var(--rule)] bg-[var(--bg-well)] p-3 text-xs lg:col-span-4">
                  <div>
                    <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Selected Pipeline</p>
                    <h3 className="font-display text-base font-bold">{selectedConstel.pipeline}</h3>
                    <div className="mt-1 flex items-center gap-2">
                      <StrategyGlyph family={selectedConstel.family} />
                      <span className="font-mono-tech">nDCG {selectedConstel['ndcg@10'].toFixed(4)}</span>
                    </div>
                  </div>

                  <div className="border-t border-[var(--rule)] pt-2">
                    <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Nearest Neighbours</p>
                    <ul className="mt-1 space-y-1 font-mono-tech text-[11px]">
                      {selectedConstel.neighbors.map((nb) => (
                        <li key={nb.pipeline} className="flex justify-between">
                          <span>{nb.pipeline}</span>
                          <span className="text-[var(--ink-3)]">d={nb.distance}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="border-t border-[var(--rule)] pt-2">
                    <p className="font-mono-tech text-[10px] uppercase text-[var(--signal-found)]">Top Wins vs BM25</p>
                    <div className="mt-1 space-y-1">
                      {selectedConstel.top_wins_vs_bm25.map((q) => (
                        <button
                          key={q.query_id}
                          type="button"
                          onClick={() => openInInspector(q.dataset, q.query_id)}
                          className="flex w-full items-center justify-between border border-[var(--rule)] bg-[var(--bg-panel)] px-2 py-1 font-mono-tech text-[10px] hover:bg-[var(--bg-hover)] cursor-pointer"
                        >
                          <span className="truncate">{q.dataset}:{q.query_id.slice(0, 14)}</span>
                          <span className="text-[var(--signal-found)]">+{q.delta.toFixed(2)}</span>
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="border-t border-[var(--rule)] pt-2">
                    <p className="font-mono-tech text-[10px] uppercase text-[var(--signal-lost)]">Top Losses vs BM25</p>
                    <div className="mt-1 space-y-1">
                      {selectedConstel.top_losses_vs_bm25.map((q) => (
                        <button
                          key={q.query_id}
                          type="button"
                          onClick={() => openInInspector(q.dataset, q.query_id)}
                          className="flex w-full items-center justify-between border border-[var(--rule)] bg-[var(--bg-panel)] px-2 py-1 font-mono-tech text-[10px] hover:bg-[var(--bg-hover)] cursor-pointer"
                        >
                          <span className="truncate">{q.dataset}:{q.query_id.slice(0, 14)}</span>
                          <span className="text-[var(--signal-lost)]">{q.delta.toFixed(2)}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </FigureFrame>
      )}

      {/* ==================== TAB 3: F10 PIPELINE RAIL BUILDER ==================== */}
      {tab === 'rail' && (
        <FigureFrame
          figNumber="FIG. 2.3"
          title="Pipeline Rail Builder (F10)"
          caption="Snap components into each pipeline stage slot. Displays the exact measured grid evaluation if present, or 'Not evaluated' if the combination was not run."
          sidenote={
            <Sidenote index="3" title="No Fabrication">
              Unmeasured combinations are explicitly flagged rather than extrapolated. Use Live Run when local corpora exist.
            </Sidenote>
          }
        >
          <div className="space-y-4">
            {/* Horizontal Schematic Rail */}
            <div className="grid gap-2 md:grid-cols-5">
              {[
                {
                  label: '1. Chunker',
                  val: railChunker,
                  set: setRailChunker,
                  opts: ['none', 'fixed_128_o0', 'fixed_256_o20', 'recursive_256', 'semantic_bge', 'parent_child_128_512'],
                },
                {
                  label: '2. Retriever',
                  val: railRetriever,
                  set: setRailRetriever,
                  opts: ['tfidf', 'bm25', 'bge_small', 'gte_small', 'e5_small', 'bm25+bge', 'bm25+gte', 'bm25+e5'],
                },
                {
                  label: '3. Fusion',
                  val: railFusion,
                  set: setRailFusion,
                  opts: ['none', 'rrf', 'minmax', 'zscore'],
                },
                {
                  label: '4. Reranker',
                  val: railReranker,
                  set: setRailReranker,
                  opts: ['none', 'ms_marco_ce'],
                },
                {
                  label: '5. Cutoff k',
                  val: '10',
                  set: () => {},
                  opts: ['10'],
                },
              ].map((slot) => (
                <div key={slot.label} className="border border-[var(--rule-strong)] bg-[var(--bg-well)] p-2.5">
                  <label className="block font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">
                    {slot.label}
                  </label>
                  <select
                    aria-label={slot.label}
                    value={slot.val}
                    onChange={(e) => slot.set(e.target.value)}
                    className="mt-1.5 w-full border border-[var(--rule)] bg-[var(--bg-panel)] px-2 py-1.5 font-mono-tech text-xs text-[var(--ink-1)]"
                  >
                    {slot.opts.map((o) => (
                      <option key={o} value={o}>{o}</option>
                    ))}
                  </select>
                </div>
              ))}
            </div>

            {/* Measured Readout vs Not Evaluated */}
            <div className="border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-4">
              {railMatch ? (
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2">
                      <MarkerGlyph shape="diamond" color="var(--signal-found)" />
                      <span className="font-mono-tech text-[11px] font-semibold uppercase text-[var(--signal-found)]">
                        Evaluated in Grid ({railMatch.scope})
                      </span>
                    </div>
                    <h3 className="mt-1 font-display text-lg font-bold">{railMatch.pipeline}</h3>
                  </div>
                  <div className="flex flex-wrap gap-6 font-mono-tech text-xs">
                    <div>
                      <span className="block text-[10px] uppercase text-[var(--ink-3)]">nDCG@10</span>
                      <MetricValue value={railMatch['ndcg@10']} ciLow={railMatch.ci_low} ciHigh={railMatch.ci_high} />
                    </div>
                    <div>
                      <span className="block text-[10px] uppercase text-[var(--ink-3)]">Recall@10</span>
                      <span className="text-base font-semibold">{railMatch['recall@10'].toFixed(4)}</span>
                    </div>
                    <div>
                      <span className="block text-[10px] uppercase text-[var(--ink-3)]">p95 Latency</span>
                      <span className="text-base font-semibold">{railMatch.latency_p95_ms.toFixed(1)} ms</span>
                    </div>
                    <div>
                      <span className="block text-[10px] uppercase text-[var(--ink-3)]">Cost / 10k</span>
                      <span className="text-base font-semibold">${railMatch.cost_usd_per_10k.toFixed(4)}</span>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <span className="border border-dashed border-[var(--rule-strong)] px-2 py-0.5 font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">
                      Not Evaluated in Grid
                    </span>
                    <p className="mt-1.5 text-xs text-[var(--ink-2)]">
                      No saved run matches ({railChunker} → {railRetriever} → {railFusion} → {railReranker}). Try{' '}
                      <button
                        type="button"
                        onClick={() => {
                          setRailChunker('none');
                          setRailRetriever('bm25+bge');
                          setRailFusion('zscore');
                          setRailReranker('none');
                        }}
                        className="font-mono-tech underline cursor-pointer"
                      >
                        hybrid_zscore_bge
                      </button>{' '}
                      or run live locally below.
                    </p>
                  </div>
                </div>
              )}

              <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-[var(--rule)] pt-3">
                <Button size="sm" variant="primary" onClick={() => liveRunMutation.mutate()}>
                  <span>{liveRunMutation.isPending ? 'Running live...' : 'Run live query (HotpotQA)'}</span>
                  <ArrowRight size={13} />
                </Button>
                {liveRunMutation.data && (
                  <span className="font-mono-tech text-xs text-[var(--ink-2)]">
                    {String(liveRunMutation.data.message)}
                    {liveRunMutation.data.available
                      ? ` (${String(liveRunMutation.data.total_latency_ms)} ms total)`
                      : ''}
                  </span>
                )}
              </div>
            </div>
          </div>
        </FigureFrame>
      )}
    </div>
  );
};

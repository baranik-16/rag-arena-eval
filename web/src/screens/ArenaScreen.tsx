import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowDown, ArrowUp, GitCompare, Minus, Sparkles, X } from 'lucide-react';
import { api, type LeaderboardRow } from '../lib/api';
import { prefersReducedMotion } from '../lib/theme';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon, SwapIcon } from '../components/ui/Icon';
import { ProgressButton } from '../components/ui/InteractivePrimitives';
import { MaskReveal, MaskedScroller } from '../components/ui/MaskReveal';
import {
  Button,
  Card,
  EmptyState,
  PillGroup,
  Skeleton,
  StrategyChip,
  TrustBadge,
} from '../components/ui/Primitives';

type DatasetChoice = 'macro' | 'scifact' | 'fiqa' | 'nfcorpus' | 'hotpotqa' | 'qasper';
type MetricChoice =
  | 'ndcg@10'
  | 'recall@10'
  | 'mrr@10'
  | 'full_support_recall@10'
  | 'token_f1'
  | 'faithfulness'
  | 'latency_p95_ms'
  | 'cost_usd_per_10k';

const DATASET_OPTIONS: Array<{ value: DatasetChoice; label: string }> = [
  { value: 'macro', label: 'Macro (5 Sets)' },
  { value: 'scifact', label: 'SciFact' },
  { value: 'fiqa', label: 'FiQA' },
  { value: 'nfcorpus', label: 'NFCorpus' },
  { value: 'hotpotqa', label: 'HotpotQA' },
  { value: 'qasper', label: 'Qasper' },
];

const METRIC_OPTIONS: Array<{ value: MetricChoice; label: string }> = [
  { value: 'ndcg@10', label: 'nDCG@10' },
  { value: 'recall@10', label: 'Recall@10' },
  { value: 'mrr@10', label: 'MRR@10' },
  { value: 'full_support_recall@10', label: 'Full-Support' },
  { value: 'token_f1', label: 'Token-F1' },
  { value: 'faithfulness', label: 'Faithfulness' },
  { value: 'latency_p95_ms', label: 'Latency p95' },
  { value: 'cost_usd_per_10k', label: 'Cost / 10k' },
];

function formatMetric(metric: MetricChoice, val: number | null | undefined): string {
  if (val === null || val === undefined) return '—';
  if (metric === 'latency_p95_ms') return `${val.toFixed(1)} ms`;
  if (metric === 'cost_usd_per_10k') return `$${val.toFixed(4)}`;
  return val.toFixed(4);
}

export const ArenaScreen: React.FC = () => {
  const [dataset, setDataset] = useState<DatasetChoice>('macro');
  const [metric, setMetric] = useState<MetricChoice>('ndcg@10');
  const [handoffSkeleton, setHandoffSkeleton] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [replayCount, setReplayCount] = useState<number | null>(null);
  const [replayStatus, setReplayStatus] = useState<'idle' | 'running' | 'done'>('idle');
  const prevRanksRef = useRef<Record<string, number>>({});
  const [rankDeltas, setRankDeltas] = useState<Record<string, number>>({});

  const { data, isLoading, isError, refetch } = useQuery({
    queryKey: ['leaderboard', dataset, metric],
    queryFn: () => api.leaderboard(dataset, metric),
  });

  // Tap pill -> brief skeleton -> crossfade + blur handoff (total < 340ms, Doherty Threshold)
  const triggerDatasetChange = (next: DatasetChoice) => {
    if (next === dataset) return;
    setDataset(next);
    setReplayCount(null);
    setReplayStatus('idle');
    if (!prefersReducedMotion()) {
      setHandoffSkeleton(true);
      window.setTimeout(() => setHandoffSkeleton(false), 170);
    }
  };

  const triggerMetricChange = (next: MetricChoice) => {
    if (next === metric) return;
    if (data?.rows) {
      const snap: Record<string, number> = {};
      data.rows.forEach((r) => {
        snap[r.pipeline] = r.rank;
      });
      prevRanksRef.current = snap;
    }
    setMetric(next);
  };

  useEffect(() => {
    if (!data?.rows) return;
    const prev = prevRanksRef.current;
    if (Object.keys(prev).length > 0) {
      const nextDeltas: Record<string, number> = {};
      data.rows.forEach((r) => {
        if (prev[r.pipeline] !== undefined) {
          nextDeltas[r.pipeline] = prev[r.pipeline] - r.rank; // positive = moved up
        }
      });
      setRankDeltas(nextDeltas);
    }
  }, [data]);

  const rows = useMemo(() => data?.rows ?? [], [data]);
  const visibleRows = replayCount !== null ? rows.slice(0, replayCount) : rows;
  const maxVal = useMemo(() => {
    const vals = rows.map((r) => r[metric]).filter((v): v is number => typeof v === 'number');
    return vals.length ? Math.max(...vals, 1e-6) : 1;
  }, [rows, metric]);

  const toggleCompare = (pid: string) => {
    setCompareIds((prev) => {
      if (prev.includes(pid)) return prev.filter((id) => id !== pid);
      if (prev.length >= 2) return [prev[1], pid];
      return [...prev, pid];
    });
  };

  const comparedRows = useMemo(
    () => compareIds.map((id) => rows.find((r) => r.pipeline === id)).filter((r): r is LeaderboardRow => Boolean(r)),
    [compareIds, rows],
  );

  // Button-to-progress: Replay tournament config by config
  const startReplay = () => {
    if (!rows.length) return;
    setReplayStatus('running');
    setReplayCount(1);
    let idx = 1;
    const stepMs = Math.max(85, Math.min(180, Math.floor(1800 / rows.length)));
    const timer = window.setInterval(() => {
      idx += 1;
      setReplayCount(idx);
      if (idx >= rows.length) {
        window.clearInterval(timer);
        setReplayStatus('done');
        window.setTimeout(() => {
          setReplayStatus('idle');
          setReplayCount(null);
        }, 1200);
      }
    }, stepMs);
  };

  const reduced = prefersReducedMotion();

  return (
    <div className="space-y-5 pb-10">
      <MaskReveal>
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
              Leaderboard Observatory
            </p>
            <DecodeText
              as="h1"
              text="The RAG Arena"
              durationMs={700}
              className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
            />
            <p className="mt-1 text-sm text-[var(--ink-2)]">
              Tap any dataset or metric pill to re-sort live with rank deltas, 95% CIs, and side-by-side comparison.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <ProgressButton
              label="Replay tournament"
              runningLabel="Revealing"
              doneLabel="All pipelines ranked"
              status={replayStatus}
              progress={replayCount && rows.length ? replayCount / rows.length : 0}
              onClick={startReplay}
              data-testid="replay-tournament-btn"
            />
          </div>
        </div>
      </MaskReveal>

      {/* Filter Pills Bar */}
      <Card padding="sm" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <PillGroup
            layoutId="arena-dataset-pill"
            ariaLabel="Select dataset"
            options={DATASET_OPTIONS}
            value={dataset}
            onChange={triggerDatasetChange}
          />
          <span className="text-xs text-[var(--ink-3)]">
            {compareIds.length === 0
              ? 'Select any 2 pipelines to compare in place'
              : `Comparing ${compareIds.length}/2 pipelines`}
          </span>
        </div>
        <PillGroup
          layoutId="arena-metric-pill"
          ariaLabel="Select ranking metric"
          options={METRIC_OPTIONS}
          value={metric}
          onChange={triggerMetricChange}
        />
      </Card>

      {/* Expand the Same Element: In-place Side-by-Side Comparison Card (No separate modal!) */}
      <AnimatePresence>
        {comparedRows.length === 2 && (
          <motion.div
            layout
            initial={reduced ? { opacity: 1 } : { opacity: 0, scale: 0.97, y: -8 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: -8 }}
            transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
          >
            <Card className="border-[var(--accent)] bg-[var(--bg-elevated)] shadow-[var(--shadow-md)]">
              <div className="mb-4 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Icon icon={GitCompare} size={20} className="text-[var(--accent)]" />
                  <h2 className="text-sm font-semibold">Head-to-Head Pipeline Comparison</h2>
                </div>
                <Button size="sm" variant="ghost" onClick={() => setCompareIds([])}>
                  <Icon icon={X} size={16} />
                  <span>Close</span>
                </Button>
              </div>
              <div className="grid gap-4 md:grid-cols-2">
                {comparedRows.map((row, idx) => {
                  const other = comparedRows[1 - idx];
                  const deltaNdcg = row['ndcg@10'] - other['ndcg@10'];
                  const deltaLat = row.latency_p95_ms - other.latency_p95_ms;
                  return (
                    <div
                      key={row.pipeline}
                      className="rounded-2xl bg-[var(--bg-surface-2)] p-4 alpha-border"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <p className="text-sm font-semibold text-[var(--ink-1)]">{row.display_name}</p>
                          <p className="font-mono-code text-xs text-[var(--ink-3)]">{row.pipeline}</p>
                        </div>
                        <StrategyChip family={row.family} />
                      </div>
                      <div className="mt-4 grid grid-cols-3 gap-2 font-mono-code text-xs tabular-nums">
                        <div className="rounded-xl bg-[var(--bg-surface)] p-2.5 alpha-border-subtle">
                          <span className="block text-[10px] text-[var(--ink-3)]">nDCG@10</span>
                          <span className="text-sm font-semibold">{row['ndcg@10'].toFixed(4)}</span>
                          <span
                            className="block text-[10px]"
                            style={{ color: deltaNdcg >= 0 ? 'var(--ev-found)' : 'var(--ev-missed)' }}
                          >
                            {deltaNdcg >= 0 ? '+' : ''}
                            {deltaNdcg.toFixed(4)}
                          </span>
                        </div>
                        <div className="rounded-xl bg-[var(--bg-surface)] p-2.5 alpha-border-subtle">
                          <span className="block text-[10px] text-[var(--ink-3)]">Recall@10</span>
                          <span className="text-sm font-semibold">
                            {row['recall@10'] != null ? row['recall@10'].toFixed(4) : '—'}
                          </span>
                        </div>
                        <div className="rounded-xl bg-[var(--bg-surface)] p-2.5 alpha-border-subtle">
                          <span className="block text-[10px] text-[var(--ink-3)]">Latency p95</span>
                          <span className="text-sm font-semibold">{row.latency_p95_ms.toFixed(1)} ms</span>
                          <span
                            className="block text-[10px]"
                            style={{ color: deltaLat <= 0 ? 'var(--ev-found)' : 'var(--ev-missed)' }}
                          >
                            {deltaLat >= 0 ? '+' : ''}
                            {deltaLat.toFixed(1)} ms
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </Card>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Leaderboard List with Pill -> Skeleton -> Crossfade+Blur Handoff */}
      {isError ? (
        <EmptyState
          title="Could not load leaderboard"
          description="Verify that the FastAPI backend is running and try reloading."
          actionLabel="Retry"
          onAction={() => void refetch()}
        />
      ) : (
        <AnimatePresence mode="wait">
          {isLoading || handoffSkeleton ? (
            <motion.div
              key="skeleton"
              initial={{ opacity: 0.4 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.14 }}
              className="space-y-2.5"
            >
              {Array.from({ length: 8 }).map((_, i) => (
                <Skeleton key={i} className="h-16 w-full rounded-2xl" />
              ))}
            </motion.div>
          ) : (
            <motion.div
              key={`${dataset}-${metric}`}
              initial={reduced ? { opacity: 1 } : { opacity: 0, filter: 'blur(4px)' }}
              animate={{ opacity: 1, filter: 'blur(0px)' }}
              transition={{ duration: 0.2 }}
            >
              <Card padding="none" className="overflow-hidden">
                <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-3 text-xs text-[var(--ink-3)]">
                  <span>
                    Showing <strong className="text-[var(--ink-1)] tabular-nums">{visibleRows.length}</strong> pipelines · sorted by{' '}
                    <strong className="text-[var(--ink-1)]">{metric}</strong> ({data?.lower_is_better ? 'lower is better' : 'higher is better'})
                  </span>
                  <span className="hidden sm:inline">95% Bootstrap CIs & Pareto status</span>
                </div>
                <MaskedScroller
                  className="max-h-[640px] px-3"
                  role="table"
                  aria-label={`RAG Arena leaderboard for ${dataset} sorted by ${metric}`}
                >
                  <div className="space-y-1.5">
                    {visibleRows.map((row) => {
                      const val = row[metric];
                      const barPct =
                        typeof val === 'number'
                          ? data?.lower_is_better
                            ? Math.max(8, Math.min(100, (1 - val / (maxVal * 1.15)) * 100))
                            : Math.max(4, Math.min(100, (val / maxVal) * 100))
                          : 0;
                      const delta = rankDeltas[row.pipeline] ?? 0;
                      const isSelected = compareIds.includes(row.pipeline);

                      return (
                        <motion.div
                          key={row.pipeline}
                          layout={!reduced}
                          transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                          role="row"
                          className={`grid grid-cols-12 items-center gap-2 rounded-2xl px-3.5 py-3 transition-colors ${
                            isSelected
                              ? 'bg-[var(--accent-soft)] border border-[var(--accent)]'
                              : 'bg-[var(--bg-surface-2)] hover:bg-[var(--bg-surface-3)] alpha-border-subtle'
                          }`}
                        >
                          {/* Rank + Delta Arrow */}
                          <div className="col-span-2 flex items-center gap-2 sm:col-span-1">
                            <span className="font-mono-code text-sm font-semibold tabular-nums text-[var(--ink-1)]">
                              #{row.rank}
                            </span>
                            {delta !== 0 && (
                              <span
                                className="inline-flex items-center text-[11px] font-medium tabular-nums"
                                style={{ color: delta > 0 ? 'var(--ev-found)' : 'var(--ev-missed)' }}
                                title={`Rank changed by ${delta > 0 ? `+${delta}` : delta}`}
                              >
                                <SwapIcon
                                  icon={delta > 0 ? ArrowUp : delta < 0 ? ArrowDown : Minus}
                                  iconKey={`${row.pipeline}-${delta}`}
                                  size={16}
                                />
                              </span>
                            )}
                          </div>

                          {/* Pipeline Name + Family Chip */}
                          <div className="col-span-6 min-w-0 sm:col-span-4">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="truncate text-sm font-semibold text-[var(--ink-1)]">
                                {row.display_name}
                              </span>
                              {row.is_pareto && (
                                <span className="inline-flex items-center gap-0.5 rounded-full bg-[var(--ev-found-bg)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--ev-found)]">
                                  <Icon icon={Sparkles} size={16} className="!h-3 !w-3" />
                                  Pareto
                                </span>
                              )}
                            </div>
                            <div className="mt-1 flex items-center gap-2">
                              <StrategyChip family={row.family} />
                              {row.faithfulness != null && <TrustBadge score={row.faithfulness} />}
                            </div>
                          </div>

                          {/* Primary Metric Bar + 95% CI */}
                          <div className="col-span-4 sm:col-span-4">
                            <div className="flex items-baseline justify-between font-mono-code text-xs tabular-nums">
                              <span className="font-semibold text-[var(--ink-1)]">
                                {formatMetric(metric, val)}
                              </span>
                              {metric === 'ndcg@10' && row.ci_low != null && row.ci_high != null && (
                                <span className="hidden text-[10px] text-[var(--ink-3)] lg:inline">
                                  [{row.ci_low.toFixed(3)}, {row.ci_high.toFixed(3)}]
                                </span>
                              )}
                            </div>
                            <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[var(--bg-surface)]">
                              <div
                                className="h-full rounded-full transition-all duration-300"
                                style={{
                                  width: `${barPct}%`,
                                  backgroundColor:
                                    row.rank === 1 ? 'var(--accent)' : 'var(--strat-dense)',
                                }}
                              />
                            </div>
                          </div>

                          {/* Secondary Metrics + Compare Action */}
                          <div className="col-span-12 flex items-center justify-between gap-2 pt-1 sm:col-span-3 sm:justify-end sm:pt-0">
                            <div className="text-right font-mono-code text-[11px] tabular-nums text-[var(--ink-3)]">
                              <div>{row.latency_p95_ms.toFixed(1)} ms</div>
                              <div>${row.cost_usd_per_10k.toFixed(4)}/10k</div>
                            </div>
                            <Button
                              size="sm"
                              variant={isSelected ? 'primary' : 'secondary'}
                              onClick={() => toggleCompare(row.pipeline)}
                              aria-pressed={isSelected}
                            >
                              <SwapIcon icon={GitCompare} iconKey={isSelected ? 'on' : 'off'} size={16} />
                              <span>{isSelected ? 'Picked' : 'Compare'}</span>
                            </Button>
                          </div>
                        </motion.div>
                      );
                    })}
                  </div>
                </MaskedScroller>
              </Card>
            </motion.div>
          )}
        </AnimatePresence>
      )}
    </div>
  );
};

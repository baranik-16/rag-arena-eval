import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowDown, ArrowRight } from '@phosphor-icons/react';
import { api } from '../lib/api';
import { useArenaStore } from '../store/useArenaStore';
import { ChartWithTableToggle, TickAxisX, TickAxisY } from '../components/schematic/ChartKit';
import {
  Button,
  EmptyPanel,
  FigureFrame,
  MetricValue,
  Rule,
  Sidenote,
  Skeleton,
} from '../components/schematic/SchematicPrimitives';
import { Scrub } from '../components/schematic/Scrub';

interface StoryStep {
  id: string;
  fig: string;
  kicker: string;
  title: string;
  body: string;
  headline_value: number;
  headline_label: string;
  chart_type: 'grouped_bar' | 'latency_quality' | 'chunking_bar';
  series: Array<{ key: string; label: string; pen: string }>;
  data: Array<Record<string, string | number>>;
}

const StickyStepChart: React.FC<{ step: StoryStep }> = ({ step }) => {
  const W = 580;
  const H = 270;
  const pad = { top: 20, right: 20, bottom: 52, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const keys = step.series.map((s) => s.key);
  const maxVal = useMemo(() => {
    let m = 0.01;
    for (const row of step.data) {
      for (const k of keys) {
        const v = Number(row[k] ?? 0);
        if (v > m) m = v;
      }
    }
    return Math.min(1.0, Math.ceil(m * 10) / 10 + 0.05);
  }, [step.data, keys]);

  const n = Math.max(1, step.data.length);
  const groupW = plotW / n;
  const barW = Math.min(26, (groupW - 10) / Math.max(1, keys.length));
  const sy = (v: number) => pad.top + plotH - (v / maxVal) * plotH;

  const xTicks = step.data.map((d, i) => ({
    pos: pad.left + i * groupW + groupW / 2,
    label: String(d.label).slice(0, 12),
  }));
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => {
    const v = maxVal * f;
    return { pos: sy(v), label: v.toFixed(2) };
  });

  const plot = (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-3 font-mono-tech text-[11px] text-[var(--ink-2)]">
        {step.series.map((s) => (
          <span key={s.key} className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5" style={{ backgroundColor: s.pen }} aria-hidden="true" />
            <span>{s.label}</span>
          </span>
        ))}
      </div>
      <div className="w-full overflow-x-auto border border-[var(--rule)] bg-[var(--bg-paper)]">
        <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto min-w-[420px] w-full">
          {yTicks.map((t, idx) => (
            <line key={idx} x1={pad.left} y1={t.pos} x2={pad.left + plotW} y2={t.pos} stroke="var(--rule)" strokeWidth={0.7} />
          ))}
          {step.data.map((row, idx) => {
            const gx = pad.left + idx * groupW + (groupW - keys.length * barW) / 2;
            return (
              <g key={idx}>
                {step.series.map((s, si) => {
                  const val = Number(row[s.key] ?? 0);
                  const h = Math.max(1, (val / maxVal) * plotH);
                  const x = gx + si * barW;
                  const y = pad.top + plotH - h;
                  return (
                    <g key={s.key}>
                      <rect x={x} y={y} width={Math.max(4, barW - 2)} height={h} fill={s.pen} />
                      <text
                        x={x + (barW - 2) / 2}
                        y={y - 4}
                        textAnchor="middle"
                        fill="var(--ink-2)"
                        fontFamily="var(--font-mono)"
                        fontSize={8.5}
                      >
                        {val.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}
          <TickAxisX ticks={xTicks} y={pad.top + plotH} xStart={pad.left} xEnd={pad.left + plotW} />
          <TickAxisY ticks={yTicks} x={pad.left} yStart={pad.top} yEnd={pad.top + plotH} axisLabel="Score" />
        </svg>
      </div>
    </div>
  );

  const table = (
    <table className="w-full border-collapse text-left font-mono-tech text-xs">
      <thead>
        <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
          <th className="py-1.5 pr-3">Item</th>
          {step.series.map((s) => (
            <th key={s.key} className="py-1.5 pr-3">{s.label}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {step.data.map((row, idx) => (
          <tr key={idx} className="border-b border-[var(--rule)]">
            <td className="py-1.5 pr-3 font-medium">{String(row.label)}</td>
            {step.series.map((s) => (
              <td key={s.key} className="py-1.5 pr-3">{Number(row[s.key] ?? 0).toFixed(4)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );

  return <ChartWithTableToggle ariaLabel={`${step.fig}: ${step.title}`} plot={plot} table={table} />;
};

export const OverviewScreen: React.FC = () => {
  const setScreen = useArenaStore((s) => s.setScreen);
  const stopMotion = useArenaStore((s) => s.stopMotion);

  const { data: storyRaw, isLoading, isError, refetch } = useQuery({
    queryKey: ['story'],
    queryFn: api.story,
  });
  const { data: overview } = useQuery({ queryKey: ['overview'], queryFn: api.overview });
  const { data: landscapeRaw } = useQuery({ queryKey: ['landscape'], queryFn: api.landscape });

  const steps = useMemo(
    () => ((storyRaw?.steps as StoryStep[] | undefined) ?? []),
    [storyRaw],
  );
  const [activeIdx, setActiveIdx] = useState(0);
  const stepRefs = useRef<Array<HTMLElement | null>>([]);

  // Inline F1 Scrub state over real evaluated Qasper chunking & SciFact rerank depth
  const [scrubChunk, setScrubChunk] = useState(256);
  const [scrubOverlap, setScrubOverlap] = useState(20);
  const [scrubDepth, setScrubDepth] = useState(20);

  // IntersectionObserver updates active sticky chart step as reader scrolls (respects Stop Motion)
  useEffect(() => {
    if (stopMotion || steps.length === 0) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const idx = Number((entry.target as HTMLElement).dataset.stepIndex);
            if (!Number.isNaN(idx)) setActiveIdx(idx);
          }
        }
      },
      { rootMargin: '-30% 0px -50% 0px', threshold: 0.1 },
    );
    stepRefs.current.forEach((el) => {
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, [steps, stopMotion]);

  const evaluatedChunkRow = useMemo(() => {
    const pts = ((landscapeRaw?.chunking_qasper as { evaluated_points?: Array<Record<string, unknown>> })?.evaluated_points) ?? [];
    return pts.find(
      (p) =>
        p.retriever === 'dense_bge_small' &&
        Number(p.chunk_size) === scrubChunk &&
        Number(p.overlap_pct) === scrubOverlap,
    );
  }, [landscapeRaw, scrubChunk, scrubOverlap]);

  const evaluatedDepthRow = useMemo(() => {
    const pts = (landscapeRaw?.rerank_depth as Array<Record<string, unknown>> | undefined) ?? [];
    return pts.find((p) => p.dataset === 'scifact' && Number(p.depth) === scrubDepth);
  }, [landscapeRaw, scrubDepth]);

  if (isLoading) return <Skeleton className="h-96 w-full" />;
  if (isError || steps.length === 0) {
    return (
      <EmptyPanel
        title="Story data unavailable"
        description="Start the FastAPI service on port 8000 to load /story generated from /results."
        actionLabel="Retry"
        onAction={() => void refetch()}
      />
    );
  }

  const activeStep = steps[activeIdx] ?? steps[0];
  const stats = overview?.stats;

  return (
    <div className="space-y-6 pb-12">
      {/* Header & Skip-to-Data Control */}
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
            Empirical Study · 5 Real Benchmarks · 3,643 Test Queries · All Numbers From /results
          </p>
          <a
            href="#summary-table"
            className="inline-flex items-center gap-1 border border-[var(--rule-strong)] bg-[var(--bg-well)] px-2.5 py-1 font-mono-tech text-[11px] text-[var(--ink-1)] hover:bg-[var(--bg-hover)]"
          >
            <ArrowDown size={12} aria-hidden="true" />
            <span>Skip to data</span>
          </a>
        </div>
        <h1 className="mt-2 font-display text-3xl font-bold tracking-tight text-[var(--ink-1)] md:text-4xl">
          RAG Arena: Which Pipeline Choices Change Retrieval Quality?
        </h1>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-[var(--ink-2)]">
          Scroll through the seven empirical findings below, or drag the dotted numbers directly in prose to inspect
          evaluated configurations from the grid. Press <kbd className="kbd-key">Ctrl K</kbd> anywhere to run commands.
        </p>

        {/* Inline F1 Scrubbable Prose Sandbox */}
        <div className="mt-4 border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-3.5 text-sm leading-relaxed text-[var(--ink-1)]">
          <span className="mr-2 font-mono-tech text-[10px] uppercase tracking-wider text-[var(--ink-3)]">
            Interactive Readout (drag or use arrow keys):
          </span>
          On full-text Qasper papers with{' '}
          <Scrub
            label="Chunk size"
            value={scrubChunk}
            onChange={setScrubChunk}
            min={128}
            max={512}
            evaluatedValues={[128, 256, 512]}
            unit="tokens"
          />{' '}
          and{' '}
          <Scrub
            label="Chunk overlap"
            value={scrubOverlap}
            onChange={setScrubOverlap}
            min={0}
            max={20}
            evaluatedValues={[0, 20]}
            unit="% overlap"
          />
          , <code className="font-mono-tech text-xs">dense_bge_small</code> measures{' '}
          <strong className="font-metric-var">
            {evaluatedChunkRow ? Number(evaluatedChunkRow['doc_ndcg@10']).toFixed(4) : '—'}
          </strong>{' '}
          nDCG@10 with{' '}
          <strong className="font-mono-tech">
            {evaluatedChunkRow ? `${(Number(evaluatedChunkRow.evidence_split_rate) * 100).toFixed(2)}%` : '—'}
          </strong>{' '}
          evidence-split rate. On SciFact at cross-encoder rerank depth{' '}
          <Scrub
            label="Rerank depth M"
            value={scrubDepth}
            onChange={setScrubDepth}
            min={20}
            max={100}
            evaluatedValues={[20, 50, 100]}
            format={(v) => `M=${v}`}
          />
          , nDCG@10 measures{' '}
          <strong className="font-metric-var">
            {evaluatedDepthRow ? Number(evaluatedDepthRow['ndcg@10']).toFixed(4) : '—'}
          </strong>{' '}
          at{' '}
          <strong className="font-mono-tech">
            {evaluatedDepthRow ? `${Number(evaluatedDepthRow.latency_p95_ms).toFixed(1)} ms` : '—'}
          </strong>{' '}
          p95.
        </div>
      </header>

      {/* F6 — Scrollytelling Narrative (Left steps + Right Sticky Schematic Figure) */}
      <section aria-label="Empirical findings narrative" className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          {steps.map((step, idx) => {
            const active = idx === activeIdx;
            return (
              <article
                key={step.id}
                ref={(el) => {
                  stepRefs.current[idx] = el;
                }}
                data-step-index={idx}
                onClick={() => setActiveIdx(idx)}
                className={`border p-4 transition-colors cursor-pointer ${
                  active
                    ? 'border-[var(--ink-1)] bg-[var(--bg-panel)]'
                    : 'border-[var(--rule)] bg-[var(--bg-paper)] hover:bg-[var(--bg-well)]'
                }`}
              >
                <div className="flex items-center justify-between gap-2 font-mono-tech text-[10px] uppercase tracking-wider text-[var(--ink-3)]">
                  <span>{step.kicker}</span>
                  <span>{step.fig}</span>
                </div>
                <h2 className="mt-1.5 font-display text-base font-bold text-[var(--ink-1)]">{step.title}</h2>
                <p className="mt-1.5 text-xs leading-relaxed text-[var(--ink-2)]">{step.body}</p>
                <div className="mt-3 flex items-center justify-between border-t border-[var(--rule)] pt-2">
                  <span className="font-mono-tech text-[11px] text-[var(--ink-3)]">{step.headline_label}</span>
                  <MetricValue value={step.headline_value} showBar={false} />
                </div>
              </article>
            );
          })}
        </div>

        {/* Sticky Schematic Figure Column */}
        <div className="lg:col-span-7">
          <div className="lg:sticky lg:top-20 space-y-4">
            <div className="border-t border-b border-[var(--rule-strong)] bg-[var(--bg-panel)] p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rule)] pb-2">
                <div>
                  <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">
                    {activeStep.fig} · {activeStep.kicker}
                  </span>
                  <h3 className="font-display text-base font-bold text-[var(--ink-1)]">{activeStep.title}</h3>
                </div>
                <div className="flex items-center gap-1">
                  {steps.map((st, idx) => (
                    <button
                      key={st.id}
                      type="button"
                      onClick={() => setActiveIdx(idx)}
                      aria-label={`Jump to step ${idx + 1}: ${st.title}`}
                      className={`h-6 w-6 border font-mono-tech text-[10px] cursor-pointer ${
                        idx === activeIdx
                          ? 'border-[var(--ink-1)] bg-[var(--ink-1)] text-[var(--bg-paper)] font-semibold'
                          : 'border-[var(--rule)] bg-[var(--bg-well)] text-[var(--ink-2)]'
                      }`}
                    >
                      {idx + 1}
                    </button>
                  ))}
                </div>
              </div>

              <StickyStepChart step={activeStep} />

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rule)] pt-2.5 text-xs">
                <Sidenote index={activeIdx + 1} title="Reading">
                  {activeStep.headline_label}: <strong className="font-mono-tech">{activeStep.headline_value}</strong>
                </Sidenote>
                <div className="flex gap-2">
                  <Button size="sm" variant="secondary" onClick={() => setScreen('arena')}>
                    <span>Open Arena</span>
                    <ArrowRight size={13} />
                  </Button>
                  <Button size="sm" variant="secondary" onClick={() => setScreen('inspector')}>
                    <span>Query Inspector</span>
                  </Button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <Rule label="Direct Data Entry" />

      {/* Skip-to-Data Summary Anchor */}
      {stats && (
        <div id="summary-table">
          <FigureFrame
            figNumber="FIG. 1.8"
            title="Study Totals & Next Views"
            caption="Summary numbers from /results with direct links to the leaderboard, inspector, and contour landscape."
          >
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Benchmarks</span>
                <div className="mt-1 font-metric-var text-2xl font-semibold">{stats.n_datasets}</div>
                <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">{stats.n_documents.toLocaleString()} docs</span>
              </div>
              <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Test Queries</span>
                <div className="mt-1 font-metric-var text-2xl font-semibold">{stats.n_test_queries.toLocaleString()}</div>
                <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">Zero synthetic data</span>
              </div>
              <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Best Macro nDCG@10</span>
                <div className="mt-1 font-metric-var text-2xl font-semibold">{stats.best_macro_ndcg10.toFixed(4)}</div>
                <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">{stats.best_pipeline_name}</span>
              </div>
              <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Ridge Router Savings</span>
                <div className="mt-1 font-metric-var text-2xl font-semibold">−{stats.router_latency_savings_pct}%</div>
                <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">{stats.router_ndcg10.toFixed(4)} pooled</span>
              </div>
            </div>
            <div className="mt-4 flex flex-wrap gap-2">
              <Button variant="primary" onClick={() => setScreen('arena')}>Open Arena Leaderboard</Button>
              <Button variant="secondary" onClick={() => setScreen('chunking')}>Open Chunking Lab</Button>
              <Button variant="secondary" onClick={() => setScreen('tradeoffs')}>Open Quality Landscape</Button>
              <Button variant="secondary" onClick={() => setScreen('inspector')}>Open Query Inspector</Button>
            </div>
          </FigureFrame>
        </div>
      )}
    </div>
  );
};

import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowRight } from '@phosphor-icons/react';
import { api } from '../lib/api';
import { useArenaStore } from '../store/useArenaStore';
import {
  Button,
  EmptyPanel,
  FigureFrame,
  MetricValue,
  Sidenote,
  Skeleton,
  StrategyGlyph,
} from '../components/schematic/SchematicPrimitives';

export const OverviewScreen: React.FC = () => {
  const setScreen = useArenaStore((s) => s.setScreen);
  const { data: overview, isLoading, isError, refetch } = useQuery({
    queryKey: ['overview'],
    queryFn: api.overview,
  });
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: api.health });

  if (isLoading) return <Skeleton className="h-64 w-full" />;
  if (isError || !overview) {
    return (
      <EmptyPanel
        title="Backend unavailable"
        description="Start FastAPI on port 8000 (scripts/dev.ps1) and retry."
        actionLabel="Retry"
        onAction={() => void refetch()}
      />
    );
  }

  const s = overview.stats;

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <div className="flex flex-wrap items-center gap-2 font-mono-tech text-[11px] text-[var(--ink-3)]">
          <span>MODE: {health?.mode === 'full_local' ? 'FULL_LOCAL' : 'DEMO_PACK'}</span>
          <span>·</span>
          <span>5 BENCHMARKS · {s.n_test_queries.toLocaleString()} TEST QUERIES</span>
        </div>
        <h1 className="mt-2 font-display text-3xl font-bold tracking-tight text-[var(--ink-1)] md:text-4xl">
          RAG Arena: Empirical Pipeline Comparison
        </h1>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-[var(--ink-2)]">
          Measured retrieval, chunking, fusion, reranking, fine-tuning, routing, and faithfulness outcomes across
          BEIR SciFact, FiQA-2018, NFCorpus, HotpotQA, and Qasper.
        </p>
        <div className="mt-4 flex flex-wrap gap-2">
          <Button variant="primary" onClick={() => setScreen('arena')}>
            <span>Open Leaderboard</span>
            <ArrowRight size={14} />
          </Button>
          <Button variant="secondary" onClick={() => setScreen('inspector')}>
            <span>Inspect Queries</span>
          </Button>
          <Button variant="secondary" onClick={() => setScreen('tradeoffs')}>
            <span>Quality Landscape</span>
          </Button>
        </div>
      </header>

      <FigureFrame
        figNumber="FIG. 1"
        title="Summary Measurements"
        caption="Core study totals and pre-registered winners computed from saved test evaluations in /results."
        sidenote={
          <Sidenote index="1" title="Scrollytelling">
            Full 7-step sticky-chart narrative with inline scrubbable parameters is scheduled in Phase R4.
          </Sidenote>
        }
      >
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
            <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Benchmarks</span>
            <div className="mt-1 font-metric-var text-2xl font-semibold">{s.n_datasets}</div>
            <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">{s.n_documents.toLocaleString()} docs</span>
          </div>
          <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
            <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Pipelines</span>
            <div className="mt-1 font-metric-var text-2xl font-semibold">{s.n_pipelines}</div>
            <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">6 strategy families</span>
          </div>
          <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
            <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Best Macro nDCG@10</span>
            <div className="mt-1">
              <MetricValue value={s.best_macro_ndcg10} showBar={false} />
            </div>
            <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">{s.best_pipeline_name}</span>
          </div>
          <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
            <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Validated NLI Judge</span>
            <div className="mt-1 font-metric-var text-2xl font-semibold">{s.validated_judge_auc.toFixed(3)}</div>
            <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">ROC-AUC (400 cases)</span>
          </div>
        </div>
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {overview.headline_finding.highlights.map((h) => (
            <div key={h.label} className="border border-[var(--rule)] bg-[var(--bg-panel)] p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">{h.label}</span>
                <StrategyGlyph family={h.family} />
              </div>
              <p className="mt-2 font-display text-sm font-semibold">{h.value}</p>
              <p className="mt-0.5 font-mono-tech text-[11px] text-[var(--ink-2)]">{h.metric}</p>
            </div>
          ))}
        </div>
      </FigureFrame>
    </div>
  );
};

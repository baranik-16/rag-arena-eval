import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Activity, ArrowRight, Database, Search, Trophy } from 'lucide-react';
import { api } from '../lib/api';
import { useArenaStore } from '../store/useArenaStore';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon } from '../components/ui/Icon';
import { MaskReveal } from '../components/ui/MaskReveal';
import { Button, Card, EmptyState, Skeleton, StrategyChip } from '../components/ui/Primitives';

export const OverviewScreen: React.FC = () => {
  const setScreen = useArenaStore((s) => s.setScreen);
  const { data: overview, isLoading, isError, refetch } = useQuery({
    queryKey: ['overview'],
    queryFn: api.overview,
  });
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: api.health });
  const { data: datasetsRes } = useQuery({ queryKey: ['datasets'], queryFn: api.datasets });

  if (isLoading) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-52 w-full rounded-3xl" />
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-28 rounded-2xl" />
          ))}
        </div>
      </div>
    );
  }

  if (isError || !overview) {
    return (
      <EmptyState
        title="Unable to reach the RAG Arena API"
        description="Start the FastAPI backend on port 8000 (scripts/dev.ps1) and retry to load real benchmark artifacts."
        actionLabel="Retry connection"
        onAction={() => void refetch()}
      />
    );
  }

  const s = overview.stats;
  const statsStrip = [
    { label: 'Public Benchmarks', value: String(s.n_datasets), sub: `${s.n_documents.toLocaleString()} indexed docs` },
    { label: 'Pipelines Evaluated', value: String(s.n_pipelines), sub: '6 strategy families' },
    { label: 'Real Test Queries', value: s.n_test_queries.toLocaleString(), sub: 'Zero synthetic substitutes' },
    { label: 'Best Macro nDCG@10', value: s.best_macro_ndcg10.toFixed(4), sub: `${s.best_pipeline_name} · ${s.best_pipeline_latency_ms} ms` },
  ];

  return (
    <div className="space-y-7 pb-10">
      {/* Hero Section: One Italic Serif Word + Decoded Headline + Max 3 Primary Actions (Hick's Law) */}
      <MaskReveal>
        <section className="relative overflow-hidden rounded-3xl bg-hero-glow p-6 alpha-border shadow-[var(--shadow-md)] md:p-10">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[var(--bg-surface)] px-3 py-1 font-medium text-[var(--ink-2)] alpha-border">
              <span className="h-2 w-2 rounded-full bg-[var(--ev-found)]" />
              <span>
                {health?.mode === 'full_local'
                  ? 'Full Local Mode · Live Retrieval Ready'
                  : 'Demo Pack Mode · Self-Contained Artifacts'}
              </span>
            </span>
            <span className="rounded-full bg-[var(--bg-surface-2)] px-3 py-1 text-[var(--ink-3)] alpha-border-subtle">
              BEIR · HotpotQA · Qasper
            </span>
          </div>

          <DecodeText
            as="h1"
            text={overview.headline}
            italicWord={overview.italic_word}
            durationMs={820}
            className="mt-4 max-w-3xl text-3xl font-semibold tracking-tight text-[var(--ink-1)] sm:text-5xl md:leading-[1.08]"
          />

          <p className="mt-4 max-w-2xl text-sm leading-relaxed text-[var(--ink-2)] md:text-base">
            Most RAG pipelines are chosen on vibes. RAG Arena is an evaluation-first observatory measuring
            chunking, retrievers, fusion, reranking, fine-tuning, learned routing, and validated faithfulness
            across <strong className="font-semibold text-[var(--ink-1)] tabular-nums">{s.n_test_queries.toLocaleString()}</strong> real test queries.
          </p>

          {/* Max 3 primary entry points (Hick's Law) */}
          <div className="mt-7 flex flex-wrap gap-3">
            <Button variant="primary" onClick={() => setScreen('arena')}>
              <Icon icon={Trophy} size={16} />
              <span>Enter the Arena</span>
              <Icon icon={ArrowRight} size={16} />
            </Button>
            <Button variant="secondary" onClick={() => setScreen('inspector')}>
              <Icon icon={Search} size={16} />
              <span>Inspect a Query</span>
            </Button>
            <Button variant="secondary" onClick={() => setScreen('tradeoffs')}>
              <Icon icon={Activity} size={16} />
              <span>Explore Trade-Offs</span>
            </Button>
          </div>
        </section>
      </MaskReveal>

      {/* Decoded Stat Strip */}
      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        {statsStrip.map((st, idx) => (
          <MaskReveal key={st.label} delay={0.05 * idx}>
            <Card className="h-full">
              <p className="text-xs font-medium text-[var(--ink-3)]">{st.label}</p>
              <DecodeText
                as="div"
                text={st.value}
                durationMs={750 + idx * 70}
                className="mt-2 font-mono-code text-2xl font-semibold tracking-tight tabular-nums text-[var(--ink-1)] md:text-3xl"
              />
              <p className="mt-1.5 text-xs text-[var(--ink-2)]">{st.sub}</p>
            </Card>
          </MaskReveal>
        ))}
      </div>

      {/* Headline Finding Card */}
      <MaskReveal delay={0.14}>
        <Card className="space-y-5">
          <div className="flex flex-col justify-between gap-2 md:flex-row md:items-center">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-[var(--strat-hybrid-ink)]">
                Headline Empirical Finding
              </p>
              <h2 className="mt-1 text-lg font-semibold tracking-tight text-[var(--ink-1)] md:text-xl">
                {overview.headline_finding.title}
              </h2>
            </div>
            <Button size="sm" variant="ghost" onClick={() => setScreen('about')}>
              Read protocol & rules
              <Icon icon={ArrowRight} size={16} />
            </Button>
          </div>
          <p className="text-sm leading-relaxed text-[var(--ink-2)]">{overview.headline_finding.summary}</p>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {overview.headline_finding.highlights.map((h) => (
              <div
                key={h.label}
                className="rounded-xl bg-[var(--bg-surface-2)] p-3.5 alpha-border-subtle"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-[var(--ink-3)]">{h.label}</span>
                  <StrategyChip family={h.family} />
                </div>
                <p className="mt-2 text-sm font-semibold text-[var(--ink-1)]">{h.value}</p>
                <p className="mt-0.5 font-mono-code text-xs tabular-nums text-[var(--ink-2)]">{h.metric}</p>
              </div>
            ))}
          </div>
        </Card>
      </MaskReveal>

      {/* Corpus Coverage Strip */}
      {datasetsRes && (
        <MaskReveal delay={0.2}>
          <Card>
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Icon icon={Database} size={16} className="text-[var(--ink-3)]" />
                <h2 className="text-sm font-semibold">Audited Benchmark Suite</h2>
              </div>
              <span className="text-xs text-[var(--ink-3)]">Strict split discipline · zero test tuning</span>
            </div>
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
              {datasetsRes.datasets.map((d) => {
                const ds = d as Record<string, string | number | boolean>;
                return (
                  <button
                    key={String(ds.id)}
                    type="button"
                    onClick={() => setScreen('arena')}
                    className="rounded-xl bg-[var(--bg-surface-2)] p-3 text-left alpha-border-subtle transition-transform hover:-translate-y-0.5 hover:bg-[var(--bg-surface-3)] cursor-pointer"
                  >
                    <p className="text-xs font-semibold text-[var(--ink-1)]">{String(ds.name)}</p>
                    <p className="mt-0.5 text-[11px] text-[var(--ink-3)]">{String(ds.domain)}</p>
                    <div className="mt-2 flex items-center justify-between font-mono-code text-[11px] tabular-nums text-[var(--ink-2)]">
                      <span>{Number(ds.n_docs).toLocaleString()} docs</span>
                      <span>{Number(ds.n_test)} test q</span>
                    </div>
                    <p className="mt-1 text-[10px] text-[var(--ink-3)]">
                      Avg {String(ds.avg_doc_tokens)} tok · {ds.text_redistributable ? 'CC text' : 'IDs/scores'}
                    </p>
                  </button>
                );
              })}
            </div>
          </Card>
        </MaskReveal>
      )}
    </div>
  );
};

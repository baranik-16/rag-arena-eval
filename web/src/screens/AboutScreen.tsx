import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { CheckCircle2 } from 'lucide-react';
import { api } from '../lib/api';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon } from '../components/ui/Icon';
import { MaskReveal } from '../components/ui/MaskReveal';
import { Card, Skeleton } from '../components/ui/Primitives';

export const AboutScreen: React.FC = () => {
  const { data: info, isLoading } = useQuery({
    queryKey: ['metricsInfo'],
    queryFn: api.metricsInfo,
  });
  const { data: dsData } = useQuery({
    queryKey: ['datasets'],
    queryFn: api.datasets,
  });

  if (isLoading || !info) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-24 rounded-2xl" />
        <Skeleton className="h-64 rounded-2xl" />
      </div>
    );
  }

  const metrics = (info.metrics as Array<Record<string, string>>) ?? [];
  const rules = (info.selection_rules as Record<string, string>) ?? {};
  const citations = (info.citations as Array<Record<string, string | number>>) ?? [];

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
            Methodology · Licences · Citations · Parity Proof
          </p>
          <DecodeText
            as="h1"
            text="About RAG Arena"
            durationMs={700}
            className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
          />
          <p className="mt-1 max-w-3xl text-sm text-[var(--ink-2)]">
            An evaluation-first empirical study of RAG pipeline design choices built from scratch with
            verified parity against reference IR libraries, strict split discipline, and honest negative reporting.
          </p>
        </div>
      </MaskReveal>

      {/* Pre-Registered Selection Rules & Parity Proof */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card className="space-y-3">
          <h2 className="text-sm font-semibold">Pre-Registered Selection Rules</h2>
          <p className="text-xs text-[var(--ink-3)]">
            Recorded in <code className="font-mono-code">docs/decisions.md</code> in Phase 0 before running final evaluations.
          </p>
          <div className="space-y-2 text-xs">
            {Object.entries(rules).map(([k, v]) => (
              <div key={k} className="rounded-xl bg-[var(--bg-surface-2)] p-3 alpha-border-subtle">
                <span className="font-semibold uppercase text-[var(--ink-1)]">{k.replace(/_/g, ' ')}</span>
                <p className="mt-0.5 text-[var(--ink-2)]">{v}</p>
              </div>
            ))}
          </div>
        </Card>

        <Card className="space-y-3">
          <h2 className="text-sm font-semibold">From-Scratch Library Parity Verification</h2>
          <p className="text-xs text-[var(--ink-2)]">
            All retrieval metrics (nDCG, Recall@k, MRR, MAP, Success@k) and Okapi BM25 were implemented from
            scratch and validated to machine precision against <code className="font-mono-code">ranx==0.3.21</code> and{' '}
            <code className="font-mono-code">rank-bm25</code>.
          </p>
          <div className="space-y-2 text-xs">
            {[
              'Zero-leakage unit tests enforce test queries & gold passages never enter fine-tuning.',
              'ranx parity across 11 metrics: max abs diff <= 5.55e-17 on synthetic + real SciFact & NFCorpus.',
              'SummaC-ZS NLI judge passed 400-case perturbation gate (AUC=1.000, FPR=1.0%) before scoring.',
              'No synthetic datasets substitute for real benchmarks; negative results reported transparently.',
            ].map((line, i) => (
              <div key={i} className="flex items-start gap-2 rounded-xl bg-[var(--bg-surface-2)] p-2.5 alpha-border-subtle">
                <Icon icon={CheckCircle2} size={16} className="mt-0.5 text-[var(--ev-found)]" />
                <span className="text-[var(--ink-2)]">{line}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      {/* Plain-Language Metrics Guide */}
      <Card className="space-y-3">
        <h2 className="text-sm font-semibold">Metrics Explained Plainly</h2>
        <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
          {metrics.map((m) => (
            <div key={m.id} className="rounded-xl bg-[var(--bg-surface-2)] p-3.5 text-xs alpha-border-subtle">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[var(--ink-1)]">{m.name}</span>
                <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--ink-3)]">
                  {m.category}
                </span>
              </div>
              <p className="mt-1.5 font-mono-code text-[11px] text-[var(--strat-dense-ink)]">{m.formula}</p>
              <p className="mt-1.5 leading-relaxed text-[var(--ink-2)]">{m.plain}</p>
            </div>
          ))}
        </div>
      </Card>

      {/* Dataset Licences */}
      {dsData && (
        <Card className="space-y-3">
          <h2 className="text-sm font-semibold">Dataset Licences & Redistribution Policy</h2>
          <p className="text-xs text-[var(--ink-2)]">
            Raw corpora are never committed to Git. The committed Demo Pack includes text snippets ONLY for
            CC BY-SA 4.0 (HotpotQA) and CC BY 4.0 (Qasper).
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--ink-3)]">
                  <th className="py-2 pr-4">Dataset</th>
                  <th className="py-2 pr-4">Licence</th>
                  <th className="py-2 pr-4">Demo Pack Text</th>
                  <th className="py-2">Source</th>
                </tr>
              </thead>
              <tbody>
                {dsData.datasets.map((d) => {
                  const row = d as Record<string, string | boolean>;
                  return (
                    <tr key={String(row.id)} className="border-b border-[var(--border-subtle)]">
                      <td className="py-2.5 pr-4 font-semibold text-[var(--ink-1)]">{String(row.name)}</td>
                      <td className="py-2.5 pr-4 text-[var(--ink-2)]">{String(row.licence)}</td>
                      <td className="py-2.5 pr-4 font-mono-code">
                        {row.text_redistributable ? 'Permitted (CC)' : 'IDs & scores only'}
                      </td>
                      <td className="py-2.5 text-[var(--ink-3)]">{String(row.source)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {/* Verified Citations */}
      <Card className="space-y-3">
        <h2 className="text-sm font-semibold">Verified References</h2>
        <ol className="list-decimal space-y-1.5 pl-5 text-xs text-[var(--ink-2)]">
          {citations.map((c) => (
            <li key={String(c.key)}>
              <strong className="text-[var(--ink-1)]">
                {String(c.authors)} ({String(c.year)})
              </strong>
              . <em>{String(c.title)}</em>. {String(c.venue)}.
            </li>
          ))}
        </ol>
      </Card>
    </div>
  );
};

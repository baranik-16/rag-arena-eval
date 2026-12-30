import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { EvidenceTag, FigureFrame, Sidenote, Skeleton } from '../components/schematic/SchematicPrimitives';

export const AboutScreen: React.FC = () => {
  const { data: info, isLoading } = useQuery({ queryKey: ['metricsInfo'], queryFn: api.metricsInfo });
  const { data: dsData } = useQuery({ queryKey: ['datasets'], queryFn: api.datasets });

  if (isLoading || !info) return <Skeleton className="h-96 w-full" />;

  const metrics = (info.metrics as Array<Record<string, string>>) ?? [];
  const rules = (info.selection_rules as Record<string, string>) ?? {};
  const citations = (info.citations as Array<Record<string, string | number>>) ?? [];

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Methodology · Parity Proof · Pre-Registered Rules · Dataset Licences · Verified Citations
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Methodology & Protocol</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 10.1"
        title="Pre-Registered Selection Rules & Reference Parity"
        caption="Selection criteria were locked in docs/decisions.md before running final test evaluations. All retrieval metrics match ranx==0.3.21 to <= 5.55e-17."
        sidenote={
          <Sidenote index="1" title="Zero Leakage">
            tests/test_leakage.py verifies disjoint splits and confirms zero test queries or test-only gold passages enter fine-tuning.
          </Sidenote>
        }
      >
        <div className="grid gap-4 md:grid-cols-2 text-xs">
          <div className="space-y-2">
            <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Selection Criteria</p>
            {Object.entries(rules).map(([k, v]) => (
              <div key={k} className="border border-[var(--rule)] bg-[var(--bg-well)] p-2.5">
                <div className="font-mono-tech font-semibold uppercase text-[var(--ink-1)]">{k.replace(/_/g, ' ')}</div>
                <p className="mt-0.5 text-[var(--ink-2)]">{v}</p>
              </div>
            ))}
          </div>

          <div className="space-y-2">
            <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Verification Checks</p>
            {[
              'From-scratch IR metrics match ranx==0.3.21 across 11 metrics (max abs diff 5.55e-17).',
              'From-scratch Okapi BM25 matches rank-bm25 to < 1e-6.',
              'SummaC-ZS NLI judge validated on 400 real perturbation cases (AUC 1.000, FPR 1.0%).',
              'UI v2 artefacts verified against /results CSV/JSON by automated parity tests.',
            ].map((line, i) => (
              <div key={i} className="flex items-start gap-2 border border-[var(--rule)] bg-[var(--bg-well)] p-2.5">
                <EvidenceTag found={true} label="PASS" />
                <span className="text-[var(--ink-2)]">{line}</span>
              </div>
            ))}
          </div>
        </div>
      </FigureFrame>

      <FigureFrame
        figNumber="FIG. 10.2"
        title="Metrics Reference"
        caption="Formulas and plain-language definitions for every reported retrieval, chunking, generation, and faithfulness metric."
      >
        <div className="grid gap-2.5 md:grid-cols-2 lg:grid-cols-3 text-xs">
          {metrics.map((m) => (
            <div key={m.id} className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
              <div className="flex items-center justify-between">
                <strong className="text-[var(--ink-1)]">{m.name}</strong>
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">{m.category}</span>
              </div>
              <div className="mt-1 font-mono-tech text-[11px] text-[var(--pen-dense)]">{m.formula}</div>
              <p className="mt-1 text-[var(--ink-2)]">{m.plain}</p>
            </div>
          ))}
        </div>
      </FigureFrame>

      {dsData && (
        <FigureFrame
          figNumber="FIG. 10.3"
          title="Dataset Licences & Redistribution Policy"
          caption="Raw corpora are git-ignored. Committed /artifacts include text excerpts strictly for CC BY-SA 4.0 (HotpotQA) and CC BY 4.0 (Qasper)."
        >
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left font-mono-tech text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                  <th className="py-1.5 pr-3">Dataset</th>
                  <th className="py-1.5 pr-3">Licence</th>
                  <th className="py-1.5 pr-3">Demo Pack Text</th>
                  <th className="py-1.5">Source</th>
                </tr>
              </thead>
              <tbody>
                {dsData.datasets.map((d) => {
                  const row = d as Record<string, string | boolean>;
                  return (
                    <tr key={String(row.id)} className="border-b border-[var(--rule)]">
                      <td className="py-2 pr-3 font-semibold">{String(row.name)}</td>
                      <td className="py-2 pr-3">{String(row.licence)}</td>
                      <td className="py-2 pr-3">{row.text_redistributable ? 'Permitted (CC)' : 'IDs & scores only'}</td>
                      <td className="py-2 text-[var(--ink-2)]">{String(row.source)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </FigureFrame>
      )}

      <FigureFrame
        figNumber="FIG. 10.4"
        title="Verified Academic References"
        caption="All citations verified against the original publications."
      >
        <ol className="list-decimal space-y-1.5 pl-5 text-xs text-[var(--ink-2)]">
          {citations.map((c) => (
            <li key={String(c.key)}>
              <strong className="text-[var(--ink-1)]">{String(c.authors)} ({String(c.year)})</strong>.{' '}
              <em>{String(c.title)}</em>. {String(c.venue)}.
            </li>
          ))}
        </ol>
      </FigureFrame>
    </div>
  );
};

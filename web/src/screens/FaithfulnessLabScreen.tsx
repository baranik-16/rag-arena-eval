import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { EvidenceTag, FigureFrame, Sidenote, Skeleton, TrustReadout } from '../components/schematic/SchematicPrimitives';

export const FaithfulnessLabScreen: React.FC = () => {
  const { data: judgesData, isLoading } = useQuery({ queryKey: ['judges'], queryFn: api.judges });
  const judges = (judgesData?.judges as Array<Record<string, unknown>> | undefined) ?? [];

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Judge Validation & Groundedness · 400 Perturbation Cases
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Faithfulness Lab</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 8"
        title="Perturbation Judge Validation Gate"
        caption="Every faithfulness judge is evaluated on entity swaps, contradictions, unsupported claims, and wrong passages before use."
        sidenote={
          <Sidenote index="1" title="Gate Threshold">
            Judges must pass AUC &ge; 0.80, F1 &ge; 0.80, and FPR &le; 15%. Lexical overlap fails at 71.5% FPR.
          </Sidenote>
        }
      >
        {isLoading ? (
          <Skeleton className="h-48 w-full" />
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {judges.map((j) => (
              <div key={String(j.judge)} className="border border-[var(--rule-strong)] bg-[var(--bg-well)] p-3 font-mono-tech text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold">{String(j.judge)}</span>
                  <EvidenceTag found={Boolean(j.validated)} label={j.validated ? 'VALIDATED' : 'REJECTED'} />
                </div>
                <div className="mt-3 flex flex-wrap gap-3">
                  <TrustReadout score={Number(j.roc_auc)} label={`AUC ${Number(j.roc_auc).toFixed(3)}`} />
                  <span>F1 {Number(j.f1).toFixed(3)}</span>
                  <span>FPR {(Number(j.false_positive_rate) * 100).toFixed(1)}%</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </FigureFrame>
    </div>
  );
};

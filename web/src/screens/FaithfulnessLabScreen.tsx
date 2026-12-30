import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { trustPenColor } from '../lib/strategyMeta';
import {
  EvidenceTag,
  FigureFrame,
  MetricValue,
  SegmentedControl,
  Sidenote,
  Skeleton,
  TrustReadout,
} from '../components/schematic/SchematicPrimitives';

interface JudgeReport {
  judge: string;
  roc_auc: number;
  f1: number;
  fpr_unfaithful: number;
  validated: boolean;
  per_perturbation: Record<string, { roc_auc: number; false_accept_rate: number }>;
}

interface SampleAnswer {
  dataset: string;
  query_id: string;
  question: string;
  gold_answers: string[];
  pipeline: string;
  answer: string;
  token_f1: number;
  faithfulness: number;
  claims: Array<{ claim: string; entailment_score: number; contradiction_score: number; supported: boolean }>;
}

export const FaithfulnessLabScreen: React.FC = () => {
  const [ds, setDs] = useState<'hotpotqa' | 'qasper'>('hotpotqa');
  const { data: judgesData, isLoading: jLoading } = useQuery({ queryKey: ['judges'], queryFn: api.judges });
  const { data: genData, isLoading: gLoading } = useQuery({ queryKey: ['generation'], queryFn: api.generation });

  const judges = useMemo(() => ((judgesData?.judges as JudgeReport[] | undefined) ?? []), [judgesData]);
  const ragRows = useMemo(
    () => ((genData?.rows as Array<Record<string, unknown>> | undefined) ?? []).filter((r) => r.dataset === ds),
    [genData, ds],
  );
  const samples = useMemo(
    () => ((genData?.sample_answers as SampleAnswer[] | undefined) ?? []).filter((s) => s.dataset === ds),
    [genData, ds],
  );

  if (jLoading || gLoading) return <Skeleton className="h-96 w-full" />;

  const pertTypes = ['entity_number_swap', 'contradiction', 'unsupported_claim', 'wrong_passage'];

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Judge Validation Gate (400 Cases) · End-to-End Extractive RAG · Uncertainty Numerals (F7)
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Faithfulness Lab</h1>
      </header>

      {/* Fig 8.1 — Perturbation Judge Validation */}
      <FigureFrame
        figNumber="FIG. 8.1"
        title="Perturbation Validation Benchmark (400 Real Cases)"
        caption="Judges must detect entity/number swaps, direct contradictions, unsupported claims, and wrong-passage answers with AUC >= 0.80 and FPR <= 15% before headline use."
        sidenote={
          <Sidenote index="1" title="Why Sentence-Level">
            Paragraph-level MNLI previously failed at 20.5% TPR (neutral collapse); sentence-level SummaC-ZS restored AUC 1.000 and 1.0% FPR.
          </Sidenote>
        }
      >
        <div className="space-y-4">
          <div className="grid gap-3 md:grid-cols-2">
            {judges.map((j) => (
              <div
                key={j.judge}
                className={`border p-3 font-mono-tech text-xs ${
                  j.validated ? 'border-[var(--signal-found)] bg-[var(--signal-found-tint)]' : 'hatch-lost border-[var(--signal-lost)]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[var(--ink-1)]">{j.judge}</span>
                  <EvidenceTag found={j.validated} label={j.validated ? 'VALIDATED' : 'REJECTED'} />
                </div>
                <div className="mt-3 grid grid-cols-3 gap-2">
                  <div className="border border-[var(--rule)] bg-[var(--bg-panel)] p-2">
                    <span className="block text-[10px] text-[var(--ink-3)]">ROC-AUC</span>
                    <strong className="text-base">{j.roc_auc.toFixed(3)}</strong>
                  </div>
                  <div className="border border-[var(--rule)] bg-[var(--bg-panel)] p-2">
                    <span className="block text-[10px] text-[var(--ink-3)]">F1</span>
                    <strong className="text-base">{j.f1.toFixed(3)}</strong>
                  </div>
                  <div className="border border-[var(--rule)] bg-[var(--bg-panel)] p-2">
                    <span className="block text-[10px] text-[var(--ink-3)]">FPR</span>
                    <strong className="text-base">{(j.fpr_unfaithful * 100).toFixed(1)}%</strong>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left font-mono-tech text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                  <th className="py-1.5 pr-3">Perturbation Type</th>
                  {judges.map((j) => (
                    <th key={j.judge} className="py-1.5 pr-3">{j.judge} AUC</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pertTypes.map((pt) => (
                  <tr key={pt} className="border-b border-[var(--rule)]">
                    <td className="py-1.5 pr-3 font-medium">{pt.replace(/_/g, ' ')}</td>
                    {judges.map((j) => (
                      <td key={j.judge} className="py-1.5 pr-3">
                        {(j.per_perturbation?.[pt]?.roc_auc ?? 0).toFixed(3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </FigureFrame>

      {/* Fig 8.2 — End-to-End RAG Summary & Claim Support */}
      <FigureFrame
        figNumber="FIG. 8.2"
        title={`End-to-End RAG Metrics & Claim Verification (${ds.toUpperCase()})`}
        caption="RoBERTa-SQuAD2 offline extractive reader scored with validated SummaC-ZS NLI faithfulness. Uncertainty numerals show 95% bootstrap CIs."
        sidenote={
          <Sidenote index="2" title="Distractor Gap">
            On HotpotQA, stripping top-5 distractors (oracle_gold_context) lifts Token-F1 from 0.3230 to 0.4470 (+38% relative) despite &gt;96% faithfulness.
          </Sidenote>
        }
        actions={
          <SegmentedControl
            ariaLabel="RAG evaluation dataset"
            value={ds}
            onChange={setDs}
            options={[
              { value: 'hotpotqa', label: 'HotpotQA (250q)' },
              { value: 'qasper', label: 'Qasper (150q)' },
            ]}
          />
        }
      >
        <div className="space-y-4">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left font-mono-tech text-xs">
              <thead>
                <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                  <th className="py-1.5 pr-3">Pipeline</th>
                  <th className="py-1.5 pr-3">Ctx R@5</th>
                  <th className="py-1.5 pr-3">Token-F1 (95% CI)</th>
                  <th className="py-1.5 pr-3">Faithfulness (95% CI)</th>
                  <th className="py-1.5">Composite HM</th>
                </tr>
              </thead>
              <tbody>
                {ragRows.map((r) => (
                  <tr key={String(r.pipeline)} className="border-b border-[var(--rule)]">
                    <td className="py-2 pr-3 font-semibold">{String(r.pipeline)}</td>
                    <td className="py-2 pr-3">{Number(r['context_recall@5'] ?? 0).toFixed(3)}</td>
                    <td className="py-2 pr-3">
                      <MetricValue
                        value={Number(r.token_f1)}
                        ciLow={Number(r.token_f1_ci_low)}
                        ciHigh={Number(r.token_f1_ci_high)}
                      />
                    </td>
                    <td className="py-2 pr-3">
                      <MetricValue
                        value={Number(r.faithfulness)}
                        ciLow={Number(r.faithfulness_ci_low)}
                        ciHigh={Number(r.faithfulness_ci_high)}
                      />
                    </td>
                    <td className="py-2 font-semibold">{Number(r.rag_composite_hm ?? 0).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="max-h-96 space-y-2.5 overflow-y-auto border-t border-[var(--rule)] pt-3">
            {samples.slice(0, 8).map((sa, idx) => (
              <div key={`${sa.query_id}-${idx}`} className="border border-[var(--rule)] bg-[var(--bg-well)] p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[11px]">
                  <span>{sa.pipeline} · F1 {sa.token_f1.toFixed(3)}</span>
                  <TrustReadout score={sa.faithfulness} label={`NLI ${(sa.faithfulness * 100).toFixed(1)}%`} />
                </div>
                <p className="mt-1 font-medium text-[var(--ink-1)]">{sa.question}</p>
                <div className="mt-1.5 flex flex-wrap gap-3 font-mono-tech text-[11px]">
                  <span>Pred: <strong>{sa.answer || '(none)'}</strong></span>
                  <span className="text-[var(--signal-found)]">Gold: {sa.gold_answers[0]}</span>
                </div>
                <div className="mt-2 space-y-1">
                  {sa.claims.map((cl, ci) => (
                    <div
                      key={ci}
                      className="border-l-2 bg-[var(--bg-panel)] px-2.5 py-1.5 leading-relaxed text-[var(--ink-2)]"
                      style={{ borderLeftColor: trustPenColor(cl.entailment_score) }}
                    >
                      {cl.claim}{' '}
                      <span className="font-mono-tech text-[10px]" style={{ color: trustPenColor(cl.entailment_score) }}>
                        [entail {(cl.entailment_score * 100).toFixed(1)}%]
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </FigureFrame>
    </div>
  );
};

import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ShieldAlert, ShieldCheck } from 'lucide-react';
import { api } from '../lib/api';
import { trustColor } from '../lib/strategyMeta';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon } from '../components/ui/Icon';
import { MaskReveal, MaskedScroller } from '../components/ui/MaskReveal';
import { Card, PillGroup, Skeleton, TrustBadge } from '../components/ui/Primitives';

interface JudgeReport {
  judge: string;
  roc_auc: number;
  f1: number;
  false_positive_rate: number;
  validated: boolean;
  per_perturbation: Record<string, { roc_auc: number; false_accept_rate: number }>;
}

interface SampleAnswer {
  dataset: string;
  licence: string;
  query_id: string;
  question: string;
  gold_answers: string[];
  pipeline: string;
  answer: string;
  supporting_statement: string;
  token_f1: number;
  faithfulness: number;
  claims: Array<{ claim: string; entailment_score: number; contradiction_score: number; supported: boolean }>;
}

export const FaithfulnessLabScreen: React.FC = () => {
  const [sampleDs, setSampleDs] = useState<'hotpotqa' | 'qasper'>('hotpotqa');

  const { data: judgesData, isLoading: jLoading } = useQuery({
    queryKey: ['judges'],
    queryFn: api.judges,
  });
  const { data: genData, isLoading: gLoading } = useQuery({
    queryKey: ['generation'],
    queryFn: api.generation,
  });

  const judges = useMemo(
    () => ((judgesData?.judges as JudgeReport[] | undefined) ?? []),
    [judgesData],
  );
  const ragRows = useMemo(
    () =>
      ((genData?.rows as Array<Record<string, unknown>> | undefined) ?? []).filter(
        (r) => r.dataset === sampleDs,
      ),
    [genData, sampleDs],
  );
  const sampleAnswers = useMemo(
    () =>
      ((genData?.sample_answers as SampleAnswer[] | undefined) ?? []).filter(
        (s) => s.dataset === sampleDs,
      ),
    [genData, sampleDs],
  );

  const pertChart = useMemo(() => {
    const types = ['entity_number_swap', 'contradiction', 'unsupported_claim', 'wrong_passage'];
    const labels: Record<string, string> = {
      entity_number_swap: 'Entity/Num Swap',
      contradiction: 'Contradiction',
      unsupported_claim: 'Unsupported Claim',
      wrong_passage: 'Wrong Passage',
    };
    return types.map((t) => {
      const row: Record<string, string | number> = { perturbation: labels[t] };
      for (const j of judges) {
        const key = j.judge.toLowerCase().includes('nli') ? 'nli' : 'lexical';
        row[key] = Number((j.per_perturbation?.[t]?.roc_auc ?? 0).toFixed(3));
      }
      return row;
    });
  }, [judges]);

  if (jLoading || gLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-28 rounded-2xl" />
        <Skeleton className="h-80 rounded-2xl" />
      </div>
    );
  }

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
            Validated Faithfulness & Judge Reliability · 400 Perturbation Cases
          </p>
          <DecodeText
            as="h1"
            text="Faithfulness Lab"
            durationMs={700}
            className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
          />
          <p className="mt-1 text-sm text-[var(--ink-2)]">
            Before trusting any faithfulness score, we stress-tested the judge itself on entity swaps, contradictions, unsupported claims, and wrong passages.
          </p>
        </div>
      </MaskReveal>

      {/* Judge Validation Cards + Perturbation AUC Chart */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="space-y-3 lg:col-span-5">
          {judges.map((j) => (
            <Card
              key={j.judge}
              className={
                j.validated
                  ? 'border-[var(--ev-found-border)] bg-[var(--bg-elevated)]'
                  : 'border-[var(--ev-missed-border)] evidence-missed-hatch'
              }
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Icon
                    icon={j.validated ? ShieldCheck : ShieldAlert}
                    size={20}
                    className={j.validated ? 'text-[var(--ev-found)]' : 'text-[var(--ev-missed)]'}
                  />
                  <h2 className="text-sm font-semibold">{j.judge}</h2>
                </div>
                <span
                  className="rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
                  style={{
                    backgroundColor: j.validated ? 'var(--ev-found-bg)' : 'var(--ev-missed-bg)',
                    color: j.validated ? 'var(--ev-found)' : 'var(--ev-missed)',
                  }}
                >
                  {j.validated ? 'VALIDATED' : 'REJECTED'}
                </span>
              </div>
              <div className="mt-3 grid grid-cols-3 gap-2 font-mono-code text-xs tabular-nums">
                <div className="rounded-xl bg-[var(--bg-surface-2)] p-2.5">
                  <span className="block text-[10px] text-[var(--ink-3)]">ROC-AUC</span>
                  <span className="text-base font-semibold">{j.roc_auc.toFixed(3)}</span>
                </div>
                <div className="rounded-xl bg-[var(--bg-surface-2)] p-2.5">
                  <span className="block text-[10px] text-[var(--ink-3)]">F1</span>
                  <span className="text-base font-semibold">{j.f1.toFixed(3)}</span>
                </div>
                <div className="rounded-xl bg-[var(--bg-surface-2)] p-2.5">
                  <span className="block text-[10px] text-[var(--ink-3)]">FPR</span>
                  <span className="text-base font-semibold">{(j.false_positive_rate * 100).toFixed(1)}%</span>
                </div>
              </div>
            </Card>
          ))}
        </div>

        <Card className="lg:col-span-7">
          <h2 className="text-sm font-semibold">Detection ROC-AUC by Perturbation Type</h2>
          <p className="mt-0.5 text-xs text-[var(--ink-3)]">
            SummaC-ZS sentence-level NLI catches 100% of contradictions & entity swaps; lexical overlap fails completely.
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pertChart} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="perturbation" tick={{ fontSize: 11, fill: 'var(--ink-2)' }} />
                <YAxis domain={[0, 1.05]} tick={{ fontSize: 11, fill: 'var(--ink-3)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-default)',
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="nli" name="SummaC-ZS NLI (Validated)" fill="var(--ev-found)" radius={[6, 6, 0, 0]} />
                <Bar dataKey="lexical" name="Lexical Overlap (Rejected)" fill="var(--ev-missed)" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* End-to-End Trust Heat Summary per Pipeline */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold">End-to-End RAG Trust-Heat Summary</h2>
            <p className="text-xs text-[var(--ink-3)]">
              Compare Context Recall@5, Answer Token-F1, and Validated NLI Faithfulness (RoBERTa-SQuAD2 offline reader).
            </p>
          </div>
          <PillGroup
            layoutId="faith-ds-pill"
            ariaLabel="Select RAG dataset"
            value={sampleDs}
            onChange={setSampleDs}
            options={[
              { value: 'hotpotqa', label: 'HotpotQA (250q)' },
              { value: 'qasper', label: 'Qasper (150q)' },
            ]}
          />
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {ragRows.map((r) => {
            const faith = Number(r.faithfulness ?? 0);
            const f1 = Number(r.token_f1 ?? 0);
            const rec5 = Number(r['context_recall@5'] ?? 0);
            return (
              <div
                key={String(r.pipeline)}
                className="rounded-xl bg-[var(--bg-surface-2)] p-3.5 alpha-border-subtle"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--ink-1)]">
                    {String(r.pipeline).replace(/_/g, ' ')}
                  </span>
                  <TrustBadge score={faith} />
                </div>
                <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[var(--bg-surface)]">
                  <div
                    className="h-full rounded-full"
                    style={{ width: `${Math.round(faith * 100)}%`, backgroundColor: trustColor(faith) }}
                  />
                </div>
                <div className="mt-2.5 flex justify-between font-mono-code text-[11px] tabular-nums text-[var(--ink-2)]">
                  <span>Ctx R@5: {rec5.toFixed(3)}</span>
                  <span>F1: {f1.toFixed(3)}</span>
                  <span>HM: {Number(r.rag_composite_hm ?? 0).toFixed(3)}</span>
                </div>
              </div>
            );
          })}
        </div>
      </Card>

      {/* Claim-Level Groundedness Highlighter */}
      <Card>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold">Claim-Level Support Highlighter ({sampleDs.toUpperCase()} CC Samples)</h2>
            <p className="text-xs text-[var(--ink-3)]">
              Each extracted supporting claim is coloured by its SummaC-ZS entailment probability.
            </p>
          </div>
          <div className="flex items-center gap-2 text-[11px] text-[var(--ink-3)]">
            <span>Low</span>
            <div className="h-2.5 w-24 rounded-full bg-trust-gradient" />
            <span>High trust</span>
          </div>
        </div>

        <MaskedScroller className="max-h-[460px] space-y-3 pr-1">
          {sampleAnswers.slice(0, 12).map((sa, idx) => (
            <div key={`${sa.query_id}-${sa.pipeline}-${idx}`} className="rounded-xl bg-[var(--bg-surface-2)] p-3.5 text-xs alpha-border-subtle">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono-code text-[11px] text-[var(--ink-3)]">
                  {sa.pipeline} · F1 {sa.token_f1.toFixed(3)}
                </span>
                <TrustBadge score={sa.faithfulness} />
              </div>
              <p className="mt-1.5 font-semibold text-[var(--ink-1)]">{sa.question}</p>
              <div className="mt-2 flex flex-wrap gap-3 text-[11px]">
                <span>
                  <strong className="text-[var(--ink-3)]">Predicted:</strong>{' '}
                  <span className="text-[var(--ink-1)]">{sa.answer || '(no span)'}</span>
                </span>
                <span>
                  <strong className="text-[var(--ink-3)]">Gold:</strong>{' '}
                  <span className="text-[var(--ev-found)]">{sa.gold_answers[0]}</span>
                </span>
              </div>
              <div className="mt-2.5 space-y-1.5">
                {sa.claims.map((cl, ci) => {
                  const col = trustColor(cl.entailment_score);
                  return (
                    <div
                      key={ci}
                      className="rounded-lg p-2 leading-relaxed"
                      style={{
                        backgroundColor: `color-mix(in oklch, ${col} 12%, transparent)`,
                        borderLeft: `3px solid ${col}`,
                      }}
                    >
                      <span className="text-[var(--ink-1)]">{cl.claim}</span>
                      <span className="ml-2 font-mono-code text-[10px] tabular-nums" style={{ color: col }}>
                        (entail {(cl.entailment_score * 100).toFixed(1)}%)
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </MaskedScroller>
      </Card>
    </div>
  );
};

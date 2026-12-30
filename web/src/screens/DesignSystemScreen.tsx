import React, { useState } from 'react';
import type { StrategyFamily } from '../lib/api';
import { computeDimmerTokens } from '../lib/dimmer';
import { useArenaStore } from '../store/useArenaStore';
import {
  Button,
  EstimateBadge,
  EvidenceTag,
  FigureFrame,
  MetricValue,
  Rule,
  SegmentedControl,
  Sidenote,
  StrategyGlyph,
  TrustReadout,
  UncertaintyLegend,
} from '../components/schematic/SchematicPrimitives';

const FAMILIES: StrategyFamily[] = ['lexical', 'dense', 'hybrid', 'reranked', 'finetuned', 'routed'];
const DIMMER_SAMPLES = [0, 0.25, 0.48, 0.52, 0.75, 1.0];

export const DesignSystemScreen: React.FC = () => {
  const dimmer = useArenaStore((s) => s.dimmer);
  const setDimmer = useArenaStore((s) => s.setDimmer);
  const pushToast = useArenaStore((s) => s.pushToast);
  const [seg, setSeg] = useState<'paper' | 'metrics' | 'pens'>('paper');

  const liveTokens = computeDimmerTokens(dimmer);

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Hidden Specimen Route · /design · UI v2 Laboratory Schematic System
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-[var(--ink-1)] md:text-3xl">
          RAG Arena Instrument Specification
        </h1>
        <p className="mt-1 max-w-3xl text-sm text-[var(--ink-2)]">
          Solid 1px hairline rules, drafting-paper and slate surfaces, continuous contrast-clamped theme dimmer,
          SIL OFL typography with variable Roboto Flex uncertainty numerals, and Phosphor schematic icons.
        </p>
      </header>

      {/* Fig 0.1 — Continuous Dimmer Contrast Verification */}
      <FigureFrame
        figNumber="FIG. S1"
        title="Theme Dimmer Contrast Matrix (F5)"
        caption="Surface lightness interpolates continuously across Paper (0.00–0.48) and Slate (0.52–1.00) with a calibrated polarity crossover at 0.50."
        sidenote={
          <Sidenote index="1" title="WCAG AA Gate">
            Body ink maintains &ge; 4.5:1 contrast across every dimmer stop. Click any row below to jump the live dimmer.
          </Sidenote>
        }
        actions={
          <div className="flex flex-wrap items-center gap-2 font-mono-tech text-xs">
            <span>
              Live position: <strong>{liveTokens.label}</strong>
            </span>
            <span>·</span>
            <span>
              Body contrast: <strong>{liveTokens.approxLuminance.bodyContrast}:1</strong>
            </span>
            <span>·</span>
            <span>
              Secondary: <strong>{liveTokens.approxLuminance.secondaryContrast}:1</strong>
            </span>
          </div>
        }
      >
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left font-mono-tech text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                <th className="py-2 pr-3">Dimmer</th>
                <th className="py-2 pr-3">Polarity</th>
                <th className="py-2 pr-3">Surface OKLCH</th>
                <th className="py-2 pr-3">Body Ink CR</th>
                <th className="py-2 pr-3">Secondary CR</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody>
              {DIMMER_SAMPLES.map((val) => {
                const tok = computeDimmerTokens(val);
                const pass = tok.approxLuminance.bodyContrast >= 4.5 && tok.approxLuminance.secondaryContrast >= 4.5;
                return (
                  <tr key={val} className="border-b border-[var(--rule)]">
                    <td className="py-2 pr-3 font-semibold">{val.toFixed(2)}</td>
                    <td className="py-2 pr-3 uppercase">{tok.polarity}</td>
                    <td className="py-2 pr-3 text-[var(--ink-2)]">{tok.vars['--bg-paper']}</td>
                    <td className="py-2 pr-3 font-semibold text-[var(--signal-found)]">
                      {tok.approxLuminance.bodyContrast}:1
                    </td>
                    <td className="py-2 pr-3 font-semibold text-[var(--signal-found)]">
                      {tok.approxLuminance.secondaryContrast}:1 ({pass ? 'AA' : 'FAIL'})
                    </td>
                    <td className="py-2">
                      <Button size="sm" variant="secondary" onClick={() => setDimmer(val)}>
                        Set {Math.round(val * 100)}%
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </FigureFrame>

      {/* Fig 0.2 — Uncertainty Typography & Strategy Pens */}
      <FigureFrame
        figNumber="FIG. S2"
        title="Uncertainty Numerals (F7) & Strategy Pens"
        caption="Variable Roboto Flex maps narrower 95% confidence intervals to heavier, tighter glyphs and wider CIs to lighter, more open glyphs."
        sidenote={
          <Sidenote index="2" title="Redundant Encoding">
            Each strategy family pairs a pen colour with a geometric marker and a Phosphor icon so colour is never the sole channel.
          </Sidenote>
        }
      >
        <div className="space-y-5">
          <UncertaintyLegend />
          <div className="grid gap-3 sm:grid-cols-3">
            <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
              <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Narrow CI (width 0.012)</p>
              <MetricValue value={0.5293} ciLow={0.5233} ciHigh={0.5353} className="mt-2" />
            </div>
            <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
              <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Moderate CI (width 0.042)</p>
              <MetricValue value={0.4431} ciLow={0.4221} ciHigh={0.4641} className="mt-2" />
            </div>
            <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
              <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Wide CI (width 0.078)</p>
              <MetricValue value={0.3486} ciLow={0.3096} ciHigh={0.3876} className="mt-2" />
            </div>
          </div>

          <Rule label="Strategy Pens & Status Tags" />

          <div className="flex flex-wrap items-center gap-2">
            {FAMILIES.map((f) => (
              <StrategyGlyph key={f} family={f} />
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <EvidenceTag found={true} />
            <EvidenceTag found={false} label="Dropped at rank 14" />
            <EstimateBadge />
            <TrustReadout score={0.963} label="96.3% NLI" />
            <TrustReadout score={0.42} label="42.0% NLI" />
          </div>

          <Rule label="Controls & Undo Toast Confirmation" />

          <div className="flex flex-wrap items-center gap-3">
            <SegmentedControl
              ariaLabel="Specimen segment"
              value={seg}
              onChange={setSeg}
              options={[
                { value: 'paper', label: 'Paper' },
                { value: 'metrics', label: 'Metrics', badge: '7' },
                { value: 'pens', label: 'Pens', badge: '6' },
              ]}
            />
            <Button
              variant="danger"
              onClick={() =>
                pushToast('Demo destructive action triggered', {
                  tone: 'lost',
                  durationMs: 5000,
                  onUndo: () => pushToast('State restored via Undo', { tone: 'found' }),
                })
              }
            >
              Test Undo Toast
            </Button>
          </div>
        </div>
      </FigureFrame>
    </div>
  );
};

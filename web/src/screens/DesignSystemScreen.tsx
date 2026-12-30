import React, { useState } from 'react';
import { Bookmark, BookmarkCheck, Sparkles } from 'lucide-react';
import type { StrategyFamily } from '../lib/api';
import { DecodeText } from '../components/ui/DecodeText';
import { SwapIcon } from '../components/ui/Icon';
import {
  HoldButton,
  OriginPopover,
  ProgressButton,
  PulseConfirm,
  RubberSlider,
} from '../components/ui/InteractivePrimitives';
import { MaskReveal } from '../components/ui/MaskReveal';
import {
  Button,
  Card,
  EvidenceBadge,
  PillGroup,
  StrategyChip,
  TrustBadge,
} from '../components/ui/Primitives';
import { useArenaStore } from '../store/useArenaStore';

const FAMILIES: StrategyFamily[] = ['lexical', 'dense', 'hybrid', 'reranked', 'finetuned', 'routed'];

export const DesignSystemScreen: React.FC = () => {
  const pushToast = useArenaStore((s) => s.pushToast);
  const [pillVal, setPillVal] = useState<'a' | 'b' | 'c'>('a');
  const [sliderVal, setSliderVal] = useState(256);
  const [saved, setSaved] = useState(false);
  const [pulseKey, setPulseKey] = useState(0);
  const [progStatus, setProgStatus] = useState<'idle' | 'running' | 'done'>('idle');
  const [prog, setProg] = useState(0);

  const runProgress = () => {
    setProgStatus('running');
    setProg(0);
    let step = 0;
    const id = window.setInterval(() => {
      step += 1;
      setProg(step / 10);
      if (step >= 10) {
        window.clearInterval(id);
        setProgStatus('done');
        window.setTimeout(() => setProgStatus('idle'), 1400);
      }
    }, 110);
  };

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div className="rounded-3xl bg-hero-glow p-6 alpha-border">
          <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
            Hidden Route · /design
          </p>
          <DecodeText
            as="h1"
            text="Which RAG pipeline deserves your trust?"
            italicWord="trust"
            className="mt-2 text-3xl font-semibold tracking-tight md:text-4xl"
          />
          <p className="mt-2 max-w-2xl text-sm text-[var(--ink-2)]">
            OKLCH token palette, alpha borders, matched stroke-1.75 icons, blurred icon swaps,
            rubber-band sliders, origin-aware menus, hold/pulse confirmations, and View Transitions wipe.
          </p>
        </div>
      </MaskReveal>

      {/* Strategy Hues & Evidence Treatment */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <h2 className="text-sm font-semibold">Strategy-Family OKLCH Palette</h2>
          <p className="mt-1 text-xs text-[var(--ink-3)]">
            Every strategy family pairs an OKLCH hue with a unique Lucide icon (colour-blind safe).
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            {FAMILIES.map((f) => (
              <StrategyChip key={f} family={f} />
            ))}
          </div>
          <div className="mt-5">
            <p className="text-xs font-medium text-[var(--ink-2)]">OKLCH Trust-Heat Scale (in oklch)</p>
            <div className="mt-2 h-3 w-full rounded-full bg-trust-gradient alpha-border-subtle" />
            <div className="mt-2 flex flex-wrap gap-2">
              <TrustBadge score={0.22} />
              <TrustBadge score={0.64} />
              <TrustBadge score={0.96} />
            </div>
          </div>
        </Card>

        <Card>
          <h2 className="text-sm font-semibold">Evidence Found vs. Missed & Alpha Borders</h2>
          <p className="mt-1 text-xs text-[var(--ink-3)]">
            Found evidence is bright & solid; missed evidence uses a diagonal hatch + icon.
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <EvidenceBadge found={true} />
            <EvidenceBadge found={false} />
          </div>
          <div className="mt-5 grid grid-cols-3 gap-2 text-center text-xs">
            <div className="rounded-xl bg-[var(--bg-surface-2)] p-3 alpha-border-subtle">subtle</div>
            <div className="rounded-xl bg-[var(--bg-surface-2)] p-3 alpha-border">default</div>
            <div className="rounded-xl bg-[var(--bg-surface-2)] p-3 alpha-border-strong">strong</div>
          </div>
        </Card>
      </div>

      {/* Interactive Motion Primitives */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card className="space-y-4">
          <h2 className="text-sm font-semibold">Rubber-Band Slider & Sliding Pills</h2>
          <RubberSlider
            label="Chunk Size (tokens) — drag past ends to feel elastic return"
            min={128}
            max={512}
            step={128}
            value={sliderVal}
            onChange={setSliderVal}
            ticks={[128, 256, 384, 512]}
            formatValue={(v) => `${v} tok`}
          />
          <PillGroup
            layoutId="design-pill-demo"
            ariaLabel="Demo tabs"
            value={pillVal}
            onChange={setPillVal}
            options={[
              { value: 'a', label: 'nDCG@10', badge: '0.529' },
              { value: 'b', label: 'Recall@10', badge: '0.559' },
              { value: 'c', label: 'Latency', badge: '58ms' },
            ]}
          />
        </Card>

        <Card className="space-y-4">
          <h2 className="text-sm font-semibold">Confirmations, Progress & Origin Menu</h2>
          <div className="flex flex-wrap items-center gap-3">
            <PulseConfirm pulseKey={pulseKey}>
              <Button
                variant="secondary"
                onClick={() => {
                  const next = !saved;
                  setSaved(next);
                  if (next) setPulseKey((k) => k + 1);
                  pushToast(next ? 'Bookmarked (Pulse confirm)' : 'Removed bookmark', 'success');
                }}
              >
                <SwapIcon icon={saved ? BookmarkCheck : Bookmark} iconKey={String(saved)} size={16} />
                <span>{saved ? 'Bookmarked' : 'Pulse Bookmark'}</span>
              </Button>
            </PulseConfirm>

            <ProgressButton
              label="Replay Tournament"
              runningLabel="Replaying"
              doneLabel="Revealed"
              status={progStatus}
              progress={prog}
              onClick={runProgress}
            />

            <HoldButton
              label="Hold to Clear"
              onConfirm={() => pushToast('Hold action confirmed!', 'warning')}
            />

            <OriginPopover
              align="left"
              trigger={({ onClick, ref }) => (
                <Button ref={ref} variant="ghost" onClick={onClick}>
                  <SwapIcon icon={Sparkles} iconKey="menu" size={16} />
                  <span>Origin Menu</span>
                </Button>
              )}
            >
              {(close) => (
                <div className="space-y-1 text-xs">
                  <p className="px-2 py-1 font-medium text-[var(--ink-3)]">Scales from trigger center</p>
                  <button
                    type="button"
                    onClick={() => {
                      pushToast('Copied link', 'success');
                      close();
                    }}
                    className="w-full rounded-lg px-2.5 py-2 text-left hover:bg-[var(--bg-surface-2)] cursor-pointer"
                  >
                    Copy shareable link
                  </button>
                </div>
              )}
            </OriginPopover>
          </div>
        </Card>
      </div>
    </div>
  );
};

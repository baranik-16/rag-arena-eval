import React from 'react';
import { Moon, Sun } from '@phosphor-icons/react';
import { computeDimmerTokens } from '../../lib/dimmer';
import { useArenaStore } from '../../store/useArenaStore';

/**
 * F5 — Continuous Paper <-> Slate Theme Dimmer.
 * Click either endpoint to snap to Paper (0) or Slate (1); drag or use Left/Right arrows
 * (Shift for 10% steps) for continuous light-level control with AA contrast guaranteed.
 */
export const ThemeDimmer: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const dimmer = useArenaStore((s) => s.dimmer);
  const setDimmer = useArenaStore((s) => s.setDimmer);
  const tokens = computeDimmerTokens(dimmer);

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    const step = e.shiftKey ? 0.1 : 0.05;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      setDimmer(Math.min(1, dimmer + step));
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      setDimmer(Math.max(0, dimmer - step));
    } else if (e.key === 'Home') {
      e.preventDefault();
      setDimmer(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setDimmer(1);
    }
  };

  return (
    <div
      className="inline-flex h-9 items-center gap-1.5 border border-[var(--rule-strong)] bg-[var(--bg-well)] px-2"
      data-testid="theme-dimmer"
    >
      <button
        type="button"
        onClick={() => setDimmer(0)}
        title="Snap to Paper theme (0%)"
        aria-label="Snap to Paper light theme"
        className={`flex h-6 w-6 items-center justify-center cursor-pointer ${
          dimmer < 0.5 ? 'text-[var(--ink-1)]' : 'text-[var(--ink-3)] hover:text-[var(--ink-1)]'
        }`}
      >
        <Sun size={14} weight={dimmer === 0 ? 'fill' : 'regular'} />
      </button>

      <div className="relative flex w-16 items-center sm:w-20">
        {/* Calibrated hairline tick marks at 0, 0.5, 1.0 */}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-1/2 left-0 right-0 h-px -translate-y-1/2 bg-[var(--rule-strong)]"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-1/2 left-1/2 h-2 w-px -translate-x-1/2 -translate-y-1/2 bg-[var(--rule-strong)]"
        />
        <input
          type="range"
          min={0}
          max={1}
          step={0.02}
          value={dimmer}
          onChange={(e) => setDimmer(Number(e.target.value))}
          onKeyDown={onKeyDown}
          aria-label="Theme light level dimmer (0 paper to 1 slate)"
          aria-valuetext={tokens.label}
          data-testid="theme-dimmer-slider"
          className="relative z-10 h-6 w-full cursor-ew-resize accent-[var(--ink-1)]"
        />
      </div>

      <button
        type="button"
        onClick={() => setDimmer(1)}
        title="Snap to Slate theme (100%)"
        aria-label="Snap to Slate dark theme"
        className={`flex h-6 w-6 items-center justify-center cursor-pointer ${
          dimmer >= 0.5 ? 'text-[var(--ink-1)]' : 'text-[var(--ink-3)] hover:text-[var(--ink-1)]'
        }`}
      >
        <Moon size={14} weight={dimmer === 1 ? 'fill' : 'regular'} />
      </button>

      {!compact && (
        <span className="hidden border-l border-[var(--rule)] pl-1.5 font-mono-tech text-[10px] text-[var(--ink-2)] xl:inline">
          {Math.round(dimmer * 100)}%
        </span>
      )}
    </div>
  );
};

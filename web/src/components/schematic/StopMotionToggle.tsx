import React from 'react';
import { Pause, Play } from '@phosphor-icons/react';
import { useArenaStore } from '../../store/useArenaStore';

/** Global Stop-motion control: freezes all non-essential animation and switches visuals to static fallbacks. */
export const StopMotionToggle: React.FC = () => {
  const stopMotion = useArenaStore((s) => s.stopMotion);
  const setStopMotion = useArenaStore((s) => s.setStopMotion);

  return (
    <button
      type="button"
      aria-pressed={stopMotion}
      onClick={() => setStopMotion(!stopMotion)}
      data-testid="stop-motion-toggle"
      title={stopMotion ? 'Motion stopped — click to enable transitions' : 'Stop all non-essential motion and use static fallbacks'}
      className={`inline-flex h-9 items-center gap-1.5 border px-2.5 font-mono-tech text-[11px] transition-colors cursor-pointer ${
        stopMotion
          ? 'border-[var(--signal-warn)] bg-[var(--signal-warn-tint)] text-[var(--signal-warn)] font-semibold'
          : 'border-[var(--rule-strong)] bg-[var(--bg-well)] text-[var(--ink-2)] hover:text-[var(--ink-1)]'
      }`}
    >
      {stopMotion ? <Play size={13} weight="fill" aria-hidden="true" /> : <Pause size={13} weight="regular" aria-hidden="true" />}
      <span className="hidden sm:inline">{stopMotion ? 'Motion off' : 'Stop motion'}</span>
    </button>
  );
};

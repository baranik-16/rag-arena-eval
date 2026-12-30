import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, useMotionValue, useSpring } from 'framer-motion';
import { Check, Loader2 } from 'lucide-react';
import { Icon } from './Icon';

/* ==========================================================================
   1. RUBBER-BAND SLIDER (elastic overscroll past edges + spring return)
   ========================================================================== */
export interface RubberSliderProps {
  min: number;
  max: number;
  step?: number;
  value: number;
  onChange: (val: number) => void;
  label: string;
  formatValue?: (val: number) => string;
  ticks?: number[];
}

export const RubberSlider: React.FC<RubberSliderProps> = ({
  min,
  max,
  step = 1,
  value,
  onChange,
  label,
  formatValue = (v) => String(v),
  ticks,
}) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const stretchRaw = useMotionValue(0);
  const stretch = useSpring(stretchRaw, { stiffness: 420, damping: 24, mass: 0.6 });

  const pct = Math.max(0, Math.min(100, ((value - min) / Math.max(1e-9, max - min)) * 100));

  const updateFromClientX = useCallback(
    (clientX: number) => {
      const el = trackRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const rawRatio = (clientX - rect.left) / rect.width;

      // Rubber-band resistance when dragging past [0, 1]
      if (rawRatio < 0) {
        stretchRaw.set(Math.max(-18, rawRatio * 42));
      } else if (rawRatio > 1) {
        stretchRaw.set(Math.min(18, (rawRatio - 1) * 42));
      } else {
        stretchRaw.set(0);
      }

      const clamped = Math.max(0, Math.min(1, rawRatio));
      const rawVal = min + clamped * (max - min);
      const snapped = Math.round(rawVal / step) * step;
      const bounded = Math.max(min, Math.min(max, Number(snapped.toFixed(6))));
      onChange(bounded);
    },
    [min, max, step, onChange, stretchRaw],
  );

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateFromClientX(e.clientX);
  };

  const onPointerUp = () => {
    draggingRef.current = false;
    stretchRaw.set(0);
  };

  return (
    <div className="w-full select-none">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-medium text-[var(--ink-2)]">{label}</span>
        <span className="rounded-md bg-[var(--bg-surface-2)] px-2 py-0.5 font-mono-code text-xs font-semibold tabular-nums text-[var(--ink-1)] alpha-border-subtle">
          {formatValue(value)}
        </span>
      </div>
      <motion.div
        ref={trackRef}
        style={{ x: stretch }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        className="relative flex h-11 cursor-ew-resize items-center touch-none"
      >
        <div className="relative h-2 w-full rounded-full bg-[var(--bg-surface-3)] alpha-border-subtle">
          <div
            className="absolute inset-y-0 left-0 rounded-full bg-[var(--accent)]"
            style={{ width: `${pct}%` }}
          />
          <div
            className="absolute top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[var(--bg-elevated)] border-2 border-[var(--accent)] shadow-[var(--shadow-sm)] transition-transform active:scale-110"
            style={{ left: `${pct}%` }}
          />
        </div>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          aria-label={label}
          onChange={(e) => onChange(Number(e.target.value))}
          className="sr-only"
        />
      </motion.div>
      {ticks && (
        <div className="flex justify-between text-[11px] tabular-nums text-[var(--ink-3)]">
          {ticks.map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => onChange(t)}
              className="px-1 py-0.5 hover:text-[var(--ink-1)] cursor-pointer"
            >
              {formatValue(t)}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

/* ==========================================================================
   2. BUTTON TO PROGRESS (button morphs into its own progress indicator)
   ========================================================================== */
export interface ProgressButtonProps {
  label: string;
  runningLabel?: string;
  doneLabel?: string;
  progress: number; // 0..1
  status: 'idle' | 'running' | 'done';
  onClick: () => void;
  className?: string;
  'data-testid'?: string;
}

export const ProgressButton: React.FC<ProgressButtonProps> = ({
  label,
  runningLabel = 'Running…',
  doneLabel = 'Complete',
  progress,
  status,
  onClick,
  className = '',
  'data-testid': testId,
}) => {
  const pct = Math.max(0, Math.min(100, Math.round(progress * 100)));
  return (
    <button
      type="button"
      data-testid={testId}
      onClick={onClick}
      disabled={status === 'running'}
      className={`relative min-h-[44px] min-w-[180px] overflow-hidden rounded-xl px-4 text-sm font-medium alpha-border shadow-[var(--shadow-sm)] transition-transform active:scale-[0.97] cursor-pointer ${
        status === 'done'
          ? 'bg-[var(--ev-found-bg)] text-[var(--ev-found)] border-[var(--ev-found-border)]'
          : 'bg-[var(--bg-surface)] text-[var(--ink-1)] hover:bg-[var(--bg-surface-2)]'
      } ${className}`}
    >
      {status === 'running' && (
        <motion.div
          className="absolute inset-y-0 left-0 bg-[var(--accent-soft)]"
          initial={{ width: '0%' }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.16, ease: 'easeOut' }}
        />
      )}
      <span className="relative z-10 inline-flex items-center justify-center gap-2 tabular-nums">
        {status === 'running' && <Loader2 size={16} className="animate-spin text-[var(--accent)]" />}
        {status === 'done' && <Icon icon={Check} size={16} />}
        <span>
          {status === 'running' ? `${runningLabel} ${pct}%` : status === 'done' ? doneLabel : label}
        </span>
      </span>
    </button>
  );
};

/* ==========================================================================
   3. HOLD TO CONFIRM (press-and-hold destructive safety button)
   ========================================================================== */
export interface HoldButtonProps {
  label: string;
  holdingLabel?: string;
  durationMs?: number;
  onConfirm: () => void;
  disabled?: boolean;
  className?: string;
  'data-testid'?: string;
}

export const HoldButton: React.FC<HoldButtonProps> = ({
  label,
  holdingLabel = 'Keep holding to confirm…',
  durationMs = 1100,
  onConfirm,
  disabled = false,
  className = '',
  'data-testid': testId,
}) => {
  const [holding, setHolding] = useState(false);
  const [progress, setProgress] = useState(0);
  const rafRef = useRef<number>(0);
  const startRef = useRef<number>(0);

  const stop = useCallback(() => {
    setHolding(false);
    setProgress(0);
    cancelAnimationFrame(rafRef.current);
  }, []);

  const start = useCallback(() => {
    if (disabled) return;
    setHolding(true);
    startRef.current = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - startRef.current) / durationMs);
      setProgress(p);
      if (p >= 1) {
        setHolding(false);
        setProgress(0);
        onConfirm();
      } else {
        rafRef.current = requestAnimationFrame(tick);
      }
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [disabled, durationMs, onConfirm]);

  useEffect(() => () => cancelAnimationFrame(rafRef.current), []);

  return (
    <button
      type="button"
      data-testid={testId}
      disabled={disabled}
      onPointerDown={start}
      onPointerUp={stop}
      onPointerLeave={stop}
      onPointerCancel={stop}
      onKeyDown={(e) => {
        if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
          e.preventDefault();
          start();
        }
      }}
      onKeyUp={(e) => {
        if (e.key === ' ' || e.key === 'Enter') {
          e.preventDefault();
          stop();
        }
      }}
      className={`relative min-h-[44px] overflow-hidden rounded-xl border border-[var(--ev-missed-border)] bg-[var(--ev-missed-bg)] px-4 text-sm font-medium text-[var(--ev-missed)] select-none disabled:opacity-40 cursor-pointer ${className}`}
    >
      <div
        className="pointer-events-none absolute inset-y-0 left-0 bg-[var(--ev-missed)] opacity-20"
        style={{ width: `${Math.round(progress * 100)}%` }}
      />
      <span className="relative z-10">{holding ? holdingLabel : label}</span>
    </button>
  );
};

/* ==========================================================================
   4. ORIGIN-AWARE POPOVER (computes transform-origin from trigger rect)
   ========================================================================== */
export interface OriginPopoverProps {
  trigger: (props: { onClick: () => void; ref: React.RefObject<HTMLButtonElement | null>; isOpen: boolean }) => React.ReactNode;
  children: (close: () => void) => React.ReactNode;
  align?: 'right' | 'left';
  widthClass?: string;
}

export const OriginPopover: React.FC<OriginPopoverProps> = ({
  trigger,
  children,
  align = 'right',
  widthClass = 'w-72',
}) => {
  const [open, setOpen] = useState(false);
  const [origin, setOrigin] = useState<string>(align === 'right' ? 'top right' : 'top left');
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  const toggle = () => {
    if (!open && btnRef.current) {
      const r = btnRef.current.getBoundingClientRect();
      const ox = align === 'right' ? `calc(100% - ${Math.round(r.width / 2)}px)` : `${Math.round(r.width / 2)}px`;
      setOrigin(`${ox} 0px`);
    }
    setOpen((v) => !v);
  };

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div ref={wrapRef} className="relative inline-block">
      {trigger({ onClick: toggle, ref: btnRef, isOpen: open })}
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, scale: 0.88, y: -4 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.9, y: -4 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            style={{ transformOrigin: origin }}
            className={`absolute top-full z-40 mt-2 ${align === 'right' ? 'right-0' : 'left-0'} ${widthClass} rounded-2xl bg-[var(--bg-elevated)] p-3 alpha-border-strong shadow-[var(--shadow-lg)]`}
          >
            {children(() => setOpen(false))}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

/* ==========================================================================
   5. PULSE TO CONFIRM (ring burst on bookmark / positive confirmation)
   ========================================================================== */
export const PulseConfirm: React.FC<{ pulseKey: number; children: React.ReactNode }> = ({
  pulseKey,
  children,
}) => (
  <span className="relative inline-flex items-center justify-center">
    {children}
    <AnimatePresence>
      {pulseKey > 0 && (
        <motion.span
          key={pulseKey}
          initial={{ scale: 0.8, opacity: 0.75 }}
          animate={{ scale: 1.9, opacity: 0 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.48, ease: [0.16, 1, 0.3, 1] }}
          className="pointer-events-none absolute inset-0 rounded-xl border-2 border-[var(--ev-found)]"
        />
      )}
    </AnimatePresence>
  </span>
);

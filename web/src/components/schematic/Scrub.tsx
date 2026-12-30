import React, { useCallback, useRef, useState } from 'react';
import { isValueEvaluated, snapToEvaluated, stepScrubValue } from '../../lib/scrub';

export interface ScrubProps {
  value: number;
  onChange: (next: number) => void;
  min: number;
  max: number;
  step?: number;
  bigStep?: number;
  evaluatedValues?: readonly number[];
  snapToGrid?: boolean;
  label: string;
  unit?: string;
  format?: (val: number) => string;
  pixelsPerStep?: number;
  onDragStateChange?: (dragging: boolean, prevValue: number | null) => void;
  className?: string;
}

/**
 * F1 — Scrubbable Number (<Scrub />).
 * Drag horizontally (pointer capture), use Left/Right/Up/Down arrows (Shift for big steps),
 * or double-click / press Enter to type an exact value. Announces updates via aria-live.
 */
export const Scrub: React.FC<ScrubProps> = ({
  value,
  onChange,
  min,
  max,
  step = 1,
  bigStep,
  evaluatedValues,
  snapToGrid = true,
  label,
  unit = '',
  format = (v) => String(v),
  pixelsPerStep = 14,
  onDragStateChange,
  className = '',
}) => {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(String(value));
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef<{ x: number; startVal: number; moved: boolean } | null>(null);

  const evaluated = isValueEvaluated(value, evaluatedValues);
  const displayText = `${format(value)}${unit ? ` ${unit}` : ''}`;

  const commitRaw = useCallback(
    (raw: number) => {
      const clamped = Math.max(min, Math.min(max, raw));
      if (snapToGrid && evaluatedValues && evaluatedValues.length > 0) {
        onChange(snapToEvaluated(clamped, evaluatedValues).value);
      } else {
        const rounded = Math.round(clamped / step) * step;
        onChange(Math.max(min, Math.min(max, Number(rounded.toFixed(6)))));
      }
    },
    [min, max, step, snapToGrid, evaluatedValues, onChange],
  );

  const onPointerDown = (e: React.PointerEvent<HTMLSpanElement>) => {
    if (editing) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStartRef.current = { x: e.clientX, startVal: value, moved: false };
    setDragging(true);
    onDragStateChange?.(true, value);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLSpanElement>) => {
    const start = dragStartRef.current;
    if (!start) return;
    const dx = e.clientX - start.x;
    if (Math.abs(dx) < 3 && !start.moved) return;
    start.moved = true;

    if (snapToGrid && evaluatedValues && evaluatedValues.length > 0) {
      const sorted = [...evaluatedValues].sort((a, b) => a - b);
      const startIdx = Math.max(
        0,
        sorted.findIndex((v) => Math.abs(v - snapToEvaluated(start.startVal, sorted).value) <= 1e-6),
      );
      const idxDelta = Math.round(dx / Math.max(18, pixelsPerStep));
      const nextIdx = Math.max(0, Math.min(sorted.length - 1, startIdx + idxDelta));
      if (sorted[nextIdx] !== value) onChange(sorted[nextIdx]);
    } else {
      const stepsDelta = Math.round(dx / pixelsPerStep);
      const mult = e.shiftKey ? (bigStep ?? step * 5) : step;
      commitRaw(start.startVal + stepsDelta * mult);
    }
  };

  const onPointerUp = () => {
    if (!dragStartRef.current) return;
    dragStartRef.current = null;
    setDragging(false);
    onDragStateChange?.(false, null);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLSpanElement>) => {
    if (editing) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      onChange(stepScrubValue(value, 1, e.shiftKey, { min, max, step, bigStep, evaluatedValues, snapToGrid }));
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      onChange(stepScrubValue(value, -1, e.shiftKey, { min, max, step, bigStep, evaluatedValues, snapToGrid }));
    } else if (e.key === 'Home') {
      e.preventDefault();
      commitRaw(min);
    } else if (e.key === 'End') {
      e.preventDefault();
      commitRaw(max);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      setDraft(String(value));
      setEditing(true);
    }
  };

  if (editing) {
    return (
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={draft}
        autoFocus
        aria-label={`Enter ${label}`}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => {
          const parsed = Number(draft);
          if (Number.isFinite(parsed)) commitRaw(parsed);
          setEditing(false);
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            const parsed = Number(draft);
            if (Number.isFinite(parsed)) commitRaw(parsed);
            setEditing(false);
          } else if (e.key === 'Escape') {
            setEditing(false);
          }
        }}
        className="inline-block w-20 border border-[var(--pen-dense)] bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono-tech text-xs text-[var(--ink-1)]"
      />
    );
  }

  return (
    <span className={`inline-flex items-center gap-1 ${className}`}>
      <span
        role="spinbutton"
        tabIndex={0}
        aria-label={label}
        aria-valuenow={value}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuetext={`${displayText}${evaluated ? '' : ', estimated'}`}
        title={`Drag horizontally, use arrow keys (Shift for large steps), or double-click to edit ${label}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onDoubleClick={() => {
          setDraft(String(value));
          setEditing(true);
        }}
        onKeyDown={onKeyDown}
        className={`scrub-token touch-none ${dragging ? 'bg-[var(--bg-hover)] font-semibold' : ''}`}
      >
        {displayText}
      </span>
      {!evaluated && (
        <span className="border border-dashed border-[var(--rule-strong)] px-1 font-mono-tech text-[9px] uppercase text-[var(--ink-3)]">
          est
        </span>
      )}
      <span className="sr-only" aria-live="polite">
        {label}: {displayText}
      </span>
    </span>
  );
};

import React, { useEffect, useState } from 'react';
import { ArrowCounterClockwise, X } from '@phosphor-icons/react';
import { useArenaStore, type UndoToastItem } from '../../store/useArenaStore';

const ToastRow: React.FC<{ item: UndoToastItem; onDismiss: () => void }> = ({ item, onDismiss }) => {
  const [remainingPct, setRemainingPct] = useState(100);

  useEffect(() => {
    const id = window.setInterval(() => {
      const elapsed = Date.now() - item.createdAt;
      const left = Math.max(0, 100 - (elapsed / item.durationMs) * 100);
      setRemainingPct(left);
    }, 80);
    return () => window.clearInterval(id);
  }, [item.createdAt, item.durationMs]);

  const borderColor =
    item.tone === 'found'
      ? 'var(--signal-found)'
      : item.tone === 'lost'
        ? 'var(--signal-lost)'
        : 'var(--rule-strong)';

  return (
    <div
      role="status"
      className="pointer-events-auto relative min-w-[280px] max-w-md border bg-[var(--bg-panel)] px-3 py-2.5 text-xs text-[var(--ink-1)]"
      style={{ borderColor }}
    >
      <div className="flex items-center justify-between gap-3">
        <span className="font-mono-tech">{item.message}</span>
        <div className="flex items-center gap-1.5">
          {item.onUndo && (
            <button
              type="button"
              onClick={() => {
                item.onUndo?.();
                onDismiss();
              }}
              className="inline-flex items-center gap-1 border border-[var(--rule-strong)] bg-[var(--bg-well)] px-2 py-1 font-mono-tech text-[11px] font-semibold text-[var(--ink-1)] hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              <ArrowCounterClockwise size={12} />
              <span>Undo</span>
            </button>
          )}
          <button
            type="button"
            aria-label="Dismiss notification"
            onClick={onDismiss}
            className="p-1 text-[var(--ink-3)] hover:text-[var(--ink-1)] cursor-pointer"
          >
            <X size={13} />
          </button>
        </div>
      </div>
      {/* Linear countdown rule */}
      <div className="mt-2 h-[2px] w-full bg-[var(--bg-well)]" aria-hidden="true">
        <div
          className="h-full"
          style={{ width: `${remainingPct}%`, backgroundColor: borderColor }}
        />
      </div>
    </div>
  );
};

export const UndoToastViewport: React.FC = () => {
  const toasts = useArenaStore((s) => s.toasts);
  const dismissToast = useArenaStore((s) => s.dismissToast);
  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed right-4 bottom-16 z-50 flex flex-col gap-2 md:bottom-4"
    >
      {toasts.map((t) => (
        <ToastRow key={t.id} item={t} onDismiss={() => dismissToast(t.id)} />
      ))}
    </div>
  );
};

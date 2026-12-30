import React, { useEffect } from 'react';
import { X } from '@phosphor-icons/react';
import { useArenaStore } from '../../store/useArenaStore';

const SHORTCUTS: Array<{ keys: string; desc: string }> = [
  { keys: 'Ctrl + K  or  /', desc: 'Open command palette (fuzzy search & structured commands)' },
  { keys: 'j / k', desc: 'Move focus down / up in Arena leaderboard and Query Inspector lists' },
  { keys: 'Space', desc: 'Open or close anchored peek panel on focused row' },
  { keys: '1 – 9', desc: 'Toggle pipeline selection in Arena leaderboard' },
  { keys: '← / → (Shift)', desc: 'Step scrubbable numbers, theme dimmer, or loupe divider' },
  { keys: 'Double-click / Enter', desc: 'Type an exact numeric value into any scrubbable number' },
  { keys: '?', desc: 'Toggle this keyboard shortcut sheet' },
  { keys: 'Esc', desc: 'Close command palette, peek panel, or shortcut sheet' },
];

export const ShortcutSheet: React.FC = () => {
  const open = useArenaStore((s) => s.shortcutSheetOpen);
  const setOpen = useArenaStore((s) => s.setShortcutSheetOpen);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, setOpen]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Keyboard shortcuts"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 px-3"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) setOpen(false);
      }}
    >
      <div className="w-full max-w-lg border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-4">
        <div className="flex items-center justify-between border-b border-[var(--rule)] pb-2.5">
          <h2 className="font-display text-base font-bold text-[var(--ink-1)]">Keyboard Shortcuts</h2>
          <button
            type="button"
            aria-label="Close shortcuts"
            onClick={() => setOpen(false)}
            className="p-1 text-[var(--ink-3)] hover:text-[var(--ink-1)] cursor-pointer"
          >
            <X size={15} />
          </button>
        </div>

        <dl className="mt-3 divide-y divide-[var(--rule)] text-xs">
          {SHORTCUTS.map((s) => (
            <div key={s.keys} className="flex items-center justify-between gap-3 py-2">
              <dt className="shrink-0">
                <kbd className="kbd-key">{s.keys}</kbd>
              </dt>
              <dd className="text-right text-[var(--ink-2)]">{s.desc}</dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
};

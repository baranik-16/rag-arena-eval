import React, { useEffect } from 'react';
import {
  BookOpen,
  ChartLineUp,
  Command,
  Compass,
  Crosshair,
  Info,
  Kanban,
  Keyboard,
  ListNumbers,
  Scissors,
  ShieldCheck,
  WarningOctagon,
  type Icon as PhosphorIcon,
} from '@phosphor-icons/react';
import { applyDimmerToDocument, applyStopMotionToDocument } from '../../lib/dimmer';
import { useArenaStore, type ScreenId } from '../../store/useArenaStore';
import { StopMotionToggle } from '../schematic/StopMotionToggle';
import { ThemeDimmer } from '../schematic/ThemeDimmer';

interface NavEntry {
  id: ScreenId;
  label: string;
  shortLabel: string;
  icon: PhosphorIcon;
  mobilePrimary?: boolean;
}

const NAV_ITEMS: NavEntry[] = [
  { id: 'overview', label: 'Overview', shortLabel: 'Story', icon: BookOpen, mobilePrimary: true },
  { id: 'arena', label: 'Arena', shortLabel: 'Arena', icon: ListNumbers, mobilePrimary: true },
  { id: 'inspector', label: 'Inspector', shortLabel: 'Inspect', icon: Crosshair, mobilePrimary: true },
  { id: 'chunking', label: 'Chunking', shortLabel: 'Chunks', icon: Scissors },
  { id: 'tradeoffs', label: 'Trade-Offs', shortLabel: 'Map', icon: ChartLineUp, mobilePrimary: true },
  { id: 'router', label: 'Router', shortLabel: 'Router', icon: Compass },
  { id: 'failures', label: 'Failures', shortLabel: 'Errors', icon: WarningOctagon },
  { id: 'faithfulness', label: 'Faithfulness', shortLabel: 'Judge', icon: ShieldCheck },
  { id: 'notebook', label: 'Board', shortLabel: 'Board', icon: Kanban, mobilePrimary: true },
  { id: 'about', label: 'Method', shortLabel: 'Method', icon: Info },
];

export const SchematicShell: React.FC<{ children: React.ReactNode; topSlot?: React.ReactNode }> = ({
  children,
  topSlot,
}) => {
  const screen = useArenaStore((s) => s.screen);
  const setScreen = useArenaStore((s) => s.setScreen);
  const dimmer = useArenaStore((s) => s.dimmer);
  const stopMotion = useArenaStore((s) => s.stopMotion);
  const boardCount = useArenaStore((s) => s.boardCards.length);
  const setPaletteOpen = useArenaStore((s) => s.setPaletteOpen);
  const setShortcutSheetOpen = useArenaStore((s) => s.setShortcutSheetOpen);

  useEffect(() => {
    applyDimmerToDocument(dimmer);
  }, [dimmer]);

  useEffect(() => {
    applyStopMotionToDocument(stopMotion);
  }, [stopMotion]);

  return (
    <div className="paper-grain min-h-screen overflow-x-clip bg-[var(--bg-paper)] text-[var(--ink-1)] pb-16 md:pb-10">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:border focus:border-[var(--ink-1)] focus:bg-[var(--ink-1)] focus:px-3 focus:py-1.5 focus:font-mono-tech focus:text-xs focus:text-[var(--bg-paper)]"
      >
        Skip to main content
      </a>

      {/* Top Instrument Bar */}
      <header className="sticky top-0 z-30 border-b border-[var(--rule-strong)] bg-[var(--bg-paper)]">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-2 px-3 md:px-5">
          {/* Instrument Title & Revision */}
          <button
            type="button"
            onClick={() => setScreen('overview')}
            className="flex min-h-[40px] shrink-0 items-center gap-2 pr-2 text-left cursor-pointer"
          >
            <span className="flex h-7 w-7 items-center justify-center border border-[var(--rule-strong)] bg-[var(--ink-1)] font-mono-tech text-xs font-semibold text-[var(--bg-paper)]">
              RA
            </span>
            <span className="leading-none">
              <span className="block font-display text-sm font-bold tracking-tight text-[var(--ink-1)]">
                RAG Arena
              </span>
              <span className="hidden font-mono-tech text-[10px] text-[var(--ink-3)] sm:block">
                BENCH · v1.1
              </span>
            </span>
          </button>

          {/* Desktop Navigation Rail */}
          <nav aria-label="Primary sections" className="hidden items-center overflow-x-auto md:flex">
            {NAV_ITEMS.map((item) => {
              const active = screen === item.id;
              const IconComp = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setScreen(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`inline-flex h-9 shrink-0 items-center gap-1.5 border-b-2 px-2.5 font-mono-tech text-[11px] transition-colors cursor-pointer ${
                    active
                      ? 'border-[var(--ink-1)] bg-[var(--bg-well)] font-semibold text-[var(--ink-1)]'
                      : 'border-transparent text-[var(--ink-3)] hover:text-[var(--ink-1)]'
                  }`}
                >
                  <IconComp size={14} weight={active ? 'duotone' : 'regular'} aria-hidden="true" />
                  <span>{item.label}</span>
                  {item.id === 'notebook' && boardCount > 0 && (
                    <span className="border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-1 text-[10px] tabular-nums text-[var(--ink-1)]">
                      {boardCount}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Utility Cluster: Command Palette trigger, Theme Dimmer (F5), Stop-Motion, Shortcuts */}
          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              data-testid="command-palette-trigger"
              aria-label="Open command palette (Ctrl+K or /)"
              className="inline-flex h-9 items-center gap-1.5 border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-2.5 font-mono-tech text-[11px] text-[var(--ink-2)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-1)] cursor-pointer"
            >
              <Command size={14} aria-hidden="true" />
              <span className="hidden lg:inline">Commands</span>
              <kbd className="kbd-key">Ctrl K</kbd>
            </button>

            <ThemeDimmer />
            <StopMotionToggle />

            <button
              type="button"
              onClick={() => setShortcutSheetOpen(true)}
              aria-label="Keyboard shortcuts (?)"
              title="Keyboard shortcuts (?)"
              data-testid="shortcut-sheet-trigger"
              className="hidden h-9 w-9 items-center justify-center border border-[var(--rule-strong)] bg-[var(--bg-well)] text-[var(--ink-2)] hover:text-[var(--ink-1)] sm:inline-flex cursor-pointer"
            >
              <Keyboard size={15} aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Optional Crossfilter Scope Strip slot */}
        {topSlot}
      </header>

      {/* Main Schematic Workspace */}
      <main id="main-content" tabIndex={-1} className="mx-auto max-w-[1440px] px-3 pt-5 outline-none md:px-5">
        {children}
      </main>

      {/* Mobile Bottom Navigation */}
      <nav
        aria-label="Mobile navigation"
        className="fixed inset-x-0 bottom-0 z-30 flex items-center justify-around border-t border-[var(--rule-strong)] bg-[var(--bg-paper)] px-1 py-1 md:hidden"
      >
        {NAV_ITEMS.filter((i) => i.mobilePrimary).map((item) => {
          const active = screen === item.id;
          const IconComp = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setScreen(item.id)}
              aria-current={active ? 'page' : undefined}
              className={`flex min-h-[44px] min-w-[56px] flex-col items-center justify-center gap-0.5 px-2 font-mono-tech text-[10px] cursor-pointer ${
                active
                  ? 'border-t-2 border-[var(--ink-1)] font-semibold text-[var(--ink-1)]'
                  : 'text-[var(--ink-3)]'
              }`}
            >
              <IconComp size={18} weight={active ? 'duotone' : 'regular'} aria-hidden="true" />
              <span>{item.shortLabel}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
};

import React, { useRef } from 'react';
import {
  Activity,
  AlertTriangle,
  BookMarked,
  Compass,
  HelpCircle,
  Home,
  Info,
  Moon,
  Scissors,
  Search,
  ShieldCheck,
  Sun,
  Trophy,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { toggleThemeWithWipe } from '../../lib/theme';
import { useArenaStore, type ScreenId } from '../../store/useArenaStore';
import { Icon, SwapIcon } from '../ui/Icon';
import { IconButton } from '../ui/Primitives';
import { OriginPopover } from '../ui/InteractivePrimitives';

interface NavItem {
  id: ScreenId;
  label: string;
  shortLabel: string;
  icon: LucideIcon;
  mobilePrimary?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', shortLabel: 'Home', icon: Home, mobilePrimary: true },
  { id: 'arena', label: 'Arena', shortLabel: 'Arena', icon: Trophy, mobilePrimary: true },
  { id: 'inspector', label: 'Query Inspector', shortLabel: 'Inspect', icon: Search, mobilePrimary: true },
  { id: 'chunking', label: 'Chunking Lab', shortLabel: 'Chunks', icon: Scissors },
  { id: 'tradeoffs', label: 'Trade-Offs', shortLabel: 'Pareto', icon: Activity, mobilePrimary: true },
  { id: 'router', label: 'Router Lab', shortLabel: 'Router', icon: Compass },
  { id: 'failures', label: 'Failure Atlas', shortLabel: 'Failures', icon: AlertTriangle },
  { id: 'faithfulness', label: 'Faithfulness', shortLabel: 'Trust', icon: ShieldCheck },
  { id: 'notebook', label: 'Notebook', shortLabel: 'Notes', icon: BookMarked, mobilePrimary: true },
  { id: 'about', label: 'About', shortLabel: 'Method', icon: Info },
];

export const AppShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const screen = useArenaStore((s) => s.screen);
  const setScreen = useArenaStore((s) => s.setScreen);
  const theme = useArenaStore((s) => s.theme);
  const setTheme = useArenaStore((s) => s.setTheme);
  const bookmarkCount = useArenaStore((s) => s.bookmarks.length);
  const themeBtnRef = useRef<HTMLButtonElement | null>(null);

  const handleThemeToggle = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    void toggleThemeWithWipe(next, themeBtnRef.current, setTheme);
  };

  return (
    <div className="min-h-screen overflow-x-clip bg-[var(--bg-canvas)] text-[var(--ink-1)] pb-20 md:pb-8">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-xl focus:bg-[var(--accent)] focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-[var(--accent-ink)]"
      >
        Skip to main content
      </a>
      {/* Top Global Bar */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[color-mix(in_oklch,var(--bg-canvas)_86%,transparent)] backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-[1380px] items-center justify-between gap-3 px-4 md:px-6">
          {/* Logo */}
          <button
            type="button"
            onClick={() => setScreen('overview')}
            className="flex min-h-[44px] items-center gap-2.5 rounded-xl pr-2 text-left cursor-pointer"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[var(--strat-hybrid-soft)] text-[var(--strat-hybrid-ink)] alpha-border">
              <Icon icon={Trophy} size={20} />
            </span>
            <span className="leading-tight">
              <span className="block text-sm font-semibold tracking-tight text-[var(--ink-1)]">
                RAG Arena
              </span>
              <span className="hidden text-[11px] text-[var(--ink-3)] sm:block">
                Retrieval Observatory
              </span>
            </span>
          </button>

          {/* Desktop Navigation Tabs */}
          <nav
            aria-label="Primary sections"
            className="hidden items-center gap-1 overflow-x-auto masked-scroll-x md:flex"
          >
            {NAV_ITEMS.map((item) => {
              const active = screen === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setScreen(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`inline-flex min-h-[38px] shrink-0 items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                    active
                      ? 'bg-[var(--bg-surface)] text-[var(--ink-1)] alpha-border shadow-[var(--shadow-sm)]'
                      : 'text-[var(--ink-3)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--ink-1)]'
                  }`}
                >
                  <Icon icon={item.icon} size={16} />
                  <span>{item.label}</span>
                  {item.id === 'notebook' && bookmarkCount > 0 && (
                    <span className="rounded-full bg-[var(--accent-soft)] px-1.5 text-[10px] font-semibold tabular-nums text-[var(--accent)]">
                      {bookmarkCount}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right Utilities: Mandatory Dark Mode Wipe + Origin-Aware Help Menu */}
          <div className="flex items-center gap-2">
            <IconButton
              ref={themeBtnRef}
              label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              onClick={handleThemeToggle}
              data-testid="theme-toggle"
            >
              <SwapIcon icon={theme === 'dark' ? Sun : Moon} iconKey={theme} size={20} />
            </IconButton>

            <OriginPopover
              align="right"
              widthClass="w-80"
              trigger={({ onClick, ref, isOpen }) => (
                <IconButton
                  ref={ref}
                  label="Help and keyboard shortcuts"
                  aria-expanded={isOpen}
                  onClick={onClick}
                  data-testid="help-menu-trigger"
                >
                  <SwapIcon icon={HelpCircle} iconKey={isOpen ? 'open' : 'closed'} size={20} />
                </IconButton>
              )}
            >
              {(close) => (
                <div className="space-y-3 text-xs">
                  <div>
                    <p className="font-semibold text-[var(--ink-1)]">RAG Arena Instrument Guide</p>
                    <p className="mt-1 text-[var(--ink-2)]">
                      Every number comes directly from saved runs across 5 real benchmarks (3,643 test queries).
                    </p>
                  </div>
                  <div className="space-y-1.5 border-t border-[var(--border-subtle)] pt-2.5">
                    <p className="font-medium text-[var(--ink-2)]">Quick jump</p>
                    <div className="grid grid-cols-2 gap-1.5">
                      {(['chunking', 'router', 'failures', 'faithfulness', 'about', 'design'] as ScreenId[]).map(
                        (id) => (
                          <button
                            key={id}
                            type="button"
                            onClick={() => {
                              setScreen(id);
                              close();
                            }}
                            className="rounded-lg bg-[var(--bg-surface-2)] px-2.5 py-2 text-left font-medium capitalize text-[var(--ink-1)] hover:bg-[var(--bg-surface-3)] cursor-pointer"
                          >
                            {id === 'design' ? 'Design Tokens' : id}
                          </button>
                        ),
                      )}
                    </div>
                  </div>
                  <div className="border-t border-[var(--border-subtle)] pt-2 text-[11px] text-[var(--ink-3)]">
                    Tip: Swipe query cards right to bookmark or left to dismiss. Hold destructive buttons to confirm.
                  </div>
                </div>
              )}
            </OriginPopover>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main id="main-content" tabIndex={-1} className="mx-auto max-w-[1380px] px-4 pt-6 outline-none md:px-6">
        {children}
      </main>

      {/* Mobile Bottom Tab Bar (Fitts's Law thumb-reach, >= 44px targets) */}
      <nav
        aria-label="Mobile navigation"
        className="fixed inset-x-0 bottom-0 z-30 flex items-center justify-around border-t border-[var(--border-default)] bg-[color-mix(in_oklch,var(--bg-canvas)_92%,transparent)] px-2 py-1.5 backdrop-blur-md md:hidden"
      >
        {NAV_ITEMS.filter((i) => i.mobilePrimary).map((item) => {
          const active = screen === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setScreen(item.id)}
              aria-current={active ? 'page' : undefined}
              className={`flex min-h-[44px] min-w-[56px] flex-col items-center justify-center gap-0.5 rounded-xl px-2 text-[11px] font-medium cursor-pointer ${
                active ? 'text-[var(--accent)] bg-[var(--accent-soft)]' : 'text-[var(--ink-3)]'
              }`}
            >
              <Icon icon={item.icon} size={20} />
              <span>{item.shortLabel}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
};

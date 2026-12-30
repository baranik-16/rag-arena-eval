/**
 * Mandatory Dark Mode Wipe controller using document.startViewTransition().
 * Expands a circular clip-path from the exact center (x, y) of the theme toggle
 * button to the farthest viewport corner over 650ms (ease-in-out).
 * Gracefully falls back to a 150ms CSS fade if unsupported or prefers-reduced-motion.
 */

export type ThemeMode = 'light' | 'dark';

const STORAGE_KEY = 'ragarena-theme';

export function getInitialTheme(): ThemeMode {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.dataset.theme;
    if (attr === 'dark' || attr === 'light') return attr;
  }
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    // ignore storage errors
  }
  if (typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    return 'dark';
  }
  return 'light';
}

export function applyThemeDom(theme: ThemeMode): void {
  document.documentElement.dataset.theme = theme;
  document.documentElement.classList.toggle('dark', theme === 'dark');
  document.documentElement.style.colorScheme = theme;
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    // ignore storage errors
  }
}

export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined') return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export async function toggleThemeWithWipe(
  nextTheme: ThemeMode,
  originEl: HTMLElement | null,
  onCommit: (t: ThemeMode) => void,
): Promise<void> {
  const reduced = prefersReducedMotion();
  const docAny = document as Document & {
    startViewTransition?: (cb: () => void) => { ready: Promise<void>; finished: Promise<void> };
  };

  if (reduced || typeof docAny.startViewTransition !== 'function') {
    document.documentElement.classList.add('theme-fade-transition');
    applyThemeDom(nextTheme);
    onCommit(nextTheme);
    window.setTimeout(() => {
      document.documentElement.classList.remove('theme-fade-transition');
    }, 160);
    return;
  }

  let cx = window.innerWidth - 36;
  let cy = 28;
  if (originEl) {
    const rect = originEl.getBoundingClientRect();
    cx = rect.left + rect.width / 2;
    cy = rect.top + rect.height / 2;
  }

  const maxRadius = Math.hypot(
    Math.max(cx, window.innerWidth - cx),
    Math.max(cy, window.innerHeight - cy),
  );

  const transition = docAny.startViewTransition(() => {
    applyThemeDom(nextTheme);
    onCommit(nextTheme);
  });

  try {
    await transition.ready;
    document.documentElement.animate(
      {
        clipPath: [
          `circle(0px at ${cx}px ${cy}px)`,
          `circle(${maxRadius}px at ${cx}px ${cy}px)`,
        ],
      },
      {
        duration: 650,
        easing: 'cubic-bezier(0.4, 0, 0.2, 1)',
        pseudoElement: '::view-transition-new(root)',
      },
    );
    await transition.finished;
  } catch {
    // ViewTransition aborted or unsupported pseudoElement
  }
}

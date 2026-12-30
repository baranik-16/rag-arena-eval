/** Global Zustand store: active route, theme, persistent Notebook (localStorage), toasts, Inspector deep-links. */

import { create } from 'zustand';
import { getInitialTheme, type ThemeMode } from '../lib/theme';

export type ScreenId =
  | 'overview'
  | 'arena'
  | 'inspector'
  | 'chunking'
  | 'tradeoffs'
  | 'router'
  | 'failures'
  | 'faithfulness'
  | 'notebook'
  | 'about'
  | 'design';

export interface BookmarkItem {
  id: string; // `${dataset}:${query_id}`
  dataset: string;
  query_id: string;
  query_label: string;
  primary_failure: string;
  note: string;
  created_at: string;
}

export interface ToastItem {
  id: string;
  message: string;
  tone?: 'neutral' | 'success' | 'warning';
}

const NOTEBOOK_KEY = 'ragarena-notebook-v1';

function loadBookmarks(): BookmarkItem[] {
  try {
    const raw = localStorage.getItem(NOTEBOOK_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveBookmarks(items: BookmarkItem[]): void {
  try {
    localStorage.setItem(NOTEBOOK_KEY, JSON.stringify(items));
  } catch {
    // ignore storage quota errors
  }
}

function initialScreenFromPath(): ScreenId {
  if (typeof window === 'undefined') return 'overview';
  const p = window.location.pathname.replace(/^\/+|\/+$/g, '').toLowerCase();
  const valid: ScreenId[] = [
    'overview',
    'arena',
    'inspector',
    'chunking',
    'tradeoffs',
    'router',
    'failures',
    'faithfulness',
    'notebook',
    'about',
    'design',
  ];
  return (valid.includes(p as ScreenId) ? p : 'overview') as ScreenId;
}

interface ArenaState {
  screen: ScreenId;
  theme: ThemeMode;
  bookmarks: BookmarkItem[];
  dismissedIds: string[];
  toasts: ToastItem[];
  inspectorTarget: { dataset: string; queryId?: string; failureFilter?: string };

  setScreen: (screen: ScreenId) => void;
  setTheme: (theme: ThemeMode) => void;
  openInInspector: (dataset: string, queryId?: string, failureFilter?: string) => void;
  toggleBookmark: (item: Omit<BookmarkItem, 'id' | 'created_at'>) => boolean;
  updateBookmarkNote: (id: string, note: string) => void;
  removeBookmark: (id: string) => void;
  clearBookmarks: () => void;
  dismissQuery: (id: string) => void;
  pushToast: (message: string, tone?: ToastItem['tone']) => void;
  dismissToast: (id: string) => void;
}

export const useArenaStore = create<ArenaState>((set, get) => ({
  screen: initialScreenFromPath(),
  theme: getInitialTheme(),
  bookmarks: loadBookmarks(),
  dismissedIds: [],
  toasts: [],
  inspectorTarget: { dataset: 'hotpotqa' },

  setScreen: (screen) => {
    set({ screen });
    if (typeof window !== 'undefined') {
      const targetUrl = screen === 'overview' ? '/' : `/${screen}`;
      if (window.location.pathname !== targetUrl) {
        window.history.pushState({ screen }, '', targetUrl);
      }
      window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
    }
  },

  setTheme: (theme) => set({ theme }),

  openInInspector: (dataset, queryId, failureFilter) => {
    set({
      inspectorTarget: { dataset, queryId, failureFilter },
      screen: 'inspector',
    });
    if (typeof window !== 'undefined') {
      window.history.pushState({ screen: 'inspector' }, '', '/inspector');
      window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
    }
  },

  toggleBookmark: (item) => {
    const id = `${item.dataset}:${item.query_id}`;
    const existing = get().bookmarks.find((b) => b.id === id);
    if (existing) {
      const next = get().bookmarks.filter((b) => b.id !== id);
      saveBookmarks(next);
      set({ bookmarks: next });
      return false;
    }
    const next: BookmarkItem[] = [
      { ...item, id, created_at: new Date().toISOString() },
      ...get().bookmarks,
    ];
    saveBookmarks(next);
    set({ bookmarks: next });
    return true;
  },

  updateBookmarkNote: (id, note) => {
    const next = get().bookmarks.map((b) => (b.id === id ? { ...b, note } : b));
    saveBookmarks(next);
    set({ bookmarks: next });
  },

  removeBookmark: (id) => {
    const next = get().bookmarks.filter((b) => b.id !== id);
    saveBookmarks(next);
    set({ bookmarks: next });
  },

  clearBookmarks: () => {
    saveBookmarks([]);
    set({ bookmarks: [] });
  },

  dismissQuery: (id) =>
    set((s) => ({
      dismissedIds: s.dismissedIds.includes(id) ? s.dismissedIds : [...s.dismissedIds, id],
    })),

  pushToast: (message, tone = 'neutral') => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    set((s) => ({ toasts: [...s.toasts.slice(-2), { id, message, tone }] }));
    window.setTimeout(() => {
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
    }, 3200);
  },

  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));

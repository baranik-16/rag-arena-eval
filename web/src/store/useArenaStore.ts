/** Global Zustand store for RAG Arena UI v2: route, dimmer (F5), stop-motion, board (F8), undo toasts, palette (F2). */

import { create } from 'zustand';
import {
  applyDimmerToDocument,
  applyStopMotionToDocument,
  clampDimmer,
  getInitialDimmer,
  getInitialStopMotion,
} from '../lib/dimmer';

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

export interface BoardCard {
  id: string;
  kind: 'query' | 'pipeline' | 'chunk' | 'note';
  title: string;
  subtitle: string;
  dataset?: string;
  refId?: string;
  failure?: string;
  note: string;
  x: number;
  y: number;
  created_at: string;
}

export interface BoardEdge {
  id: string;
  from: string;
  to: string;
  label: string;
}

export interface UndoToastItem {
  id: string;
  message: string;
  tone?: 'neutral' | 'found' | 'lost';
  durationMs: number;
  createdAt: number;
  onUndo?: () => void;
}

const BOARD_STORAGE_KEY = 'ragarena-board-v2';
const LEGACY_NOTEBOOK_KEY = 'ragarena-notebook-v1';

function loadBoardState(): { cards: BoardCard[]; edges: BoardEdge[] } {
  try {
    const raw = localStorage.getItem(BOARD_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.cards)) {
        return {
          cards: parsed.cards,
          edges: Array.isArray(parsed.edges) ? parsed.edges : [],
        };
      }
    }
    // Migrate legacy v1 bookmarks cleanly if present
    const legacy = localStorage.getItem(LEGACY_NOTEBOOK_KEY);
    if (legacy) {
      const items = JSON.parse(legacy);
      if (Array.isArray(items)) {
        const cards: BoardCard[] = items.map((b, idx) => ({
          id: String(b.id),
          kind: 'query',
          title: String(b.query_label ?? b.query_id),
          subtitle: `${String(b.dataset ?? '').toUpperCase()} · ${String(b.query_id ?? '')}`,
          dataset: b.dataset,
          refId: b.query_id,
          failure: b.primary_failure,
          note: String(b.note ?? ''),
          x: 40 + (idx % 3) * 300,
          y: 40 + Math.floor(idx / 3) * 210,
          created_at: b.created_at ?? new Date().toISOString(),
        }));
        return { cards, edges: [] };
      }
    }
  } catch {
    // ignore storage errors
  }
  return { cards: [], edges: [] };
}

function saveBoardState(cards: BoardCard[], edges: BoardEdge[]): void {
  try {
    localStorage.setItem(BOARD_STORAGE_KEY, JSON.stringify({ cards, edges }));
  } catch {
    // ignore storage quota errors
  }
}

const VALID_SCREENS: ScreenId[] = [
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

function initialScreenFromPath(): ScreenId {
  if (typeof window === 'undefined') return 'overview';
  const p = window.location.pathname.replace(/^\/+|\/+$/g, '').toLowerCase();
  if (p === 'board') return 'notebook';
  return (VALID_SCREENS.includes(p as ScreenId) ? p : 'overview') as ScreenId;
}

const initialBoard = typeof window !== 'undefined' ? loadBoardState() : { cards: [], edges: [] };

interface ArenaState {
  screen: ScreenId;
  dimmer: number;
  stopMotion: boolean;
  paletteOpen: boolean;
  shortcutSheetOpen: boolean;
  arenaDataset: string;
  arenaMetric: string;
  arenaComparePair: string[];

  boardCards: BoardCard[];
  boardEdges: BoardEdge[];
  dismissedIds: string[];
  toasts: UndoToastItem[];
  inspectorTarget: { dataset: string; queryId?: string; failureFilter?: string };

  setScreen: (screen: ScreenId) => void;
  setDimmer: (val: number) => void;
  setStopMotion: (stopped: boolean) => void;
  setPaletteOpen: (open: boolean) => void;
  setShortcutSheetOpen: (open: boolean) => void;
  setArenaParams: (patch: { dataset?: string; metric?: string; comparePair?: string[] }) => void;
  openInInspector: (dataset: string, queryId?: string, failureFilter?: string) => void;

  pinBoardCard: (card: Omit<BoardCard, 'x' | 'y' | 'created_at'> & { x?: number; y?: number }) => boolean;
  moveBoardCard: (id: string, x: number, y: number) => void;
  updateBoardCardNote: (id: string, note: string) => void;
  removeBoardCard: (id: string) => void;
  addBoardEdge: (from: string, to: string, label: string) => void;
  removeBoardEdge: (id: string) => void;
  clearBoardWithUndo: () => void;
  dismissQuery: (id: string) => void;

  pushToast: (
    message: string,
    opts?: { tone?: UndoToastItem['tone']; durationMs?: number; onUndo?: () => void },
  ) => void;
  dismissToast: (id: string) => void;
}

export const useArenaStore = create<ArenaState>((set, get) => ({
  screen: initialScreenFromPath(),
  dimmer: getInitialDimmer(),
  stopMotion: getInitialStopMotion(),
  paletteOpen: false,
  shortcutSheetOpen: false,
  arenaDataset: 'macro',
  arenaMetric: 'ndcg@10',
  arenaComparePair: [],

  boardCards: initialBoard.cards,
  boardEdges: initialBoard.edges,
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

  setDimmer: (val) => {
    const clamped = clampDimmer(val);
    applyDimmerToDocument(clamped);
    set({ dimmer: clamped });
  },

  setStopMotion: (stopped) => {
    applyStopMotionToDocument(stopped);
    set({ stopMotion: stopped });
  },

  setPaletteOpen: (open) => set({ paletteOpen: open }),
  setShortcutSheetOpen: (open) => set({ shortcutSheetOpen: open }),

  setArenaParams: (patch) =>
    set((s) => ({
      arenaDataset: patch.dataset ?? s.arenaDataset,
      arenaMetric: patch.metric ?? s.arenaMetric,
      arenaComparePair: patch.comparePair ?? s.arenaComparePair,
    })),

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

  pinBoardCard: (card) => {
    const existing = get().boardCards.find((c) => c.id === card.id);
    if (existing) {
      const next = get().boardCards.filter((c) => c.id !== card.id);
      const nextEdges = get().boardEdges.filter((e) => e.from !== card.id && e.to !== card.id);
      saveBoardState(next, nextEdges);
      set({ boardCards: next, boardEdges: nextEdges });
      return false;
    }
    const idx = get().boardCards.length;
    const nextCard: BoardCard = {
      ...card,
      x: card.x ?? 44 + (idx % 3) * 310,
      y: card.y ?? 44 + Math.floor(idx / 3) * 210,
      created_at: new Date().toISOString(),
    };
    const next = [...get().boardCards, nextCard];
    saveBoardState(next, get().boardEdges);
    set({ boardCards: next });
    return true;
  },

  moveBoardCard: (id, x, y) => {
    const next = get().boardCards.map((c) => (c.id === id ? { ...c, x: Math.round(x), y: Math.round(y) } : c));
    saveBoardState(next, get().boardEdges);
    set({ boardCards: next });
  },

  updateBoardCardNote: (id, note) => {
    const next = get().boardCards.map((c) => (c.id === id ? { ...c, note } : c));
    saveBoardState(next, get().boardEdges);
    set({ boardCards: next });
  },

  removeBoardCard: (id) => {
    const prevCards = get().boardCards;
    const prevEdges = get().boardEdges;
    const next = prevCards.filter((c) => c.id !== id);
    const nextEdges = prevEdges.filter((e) => e.from !== id && e.to !== id);
    saveBoardState(next, nextEdges);
    set({ boardCards: next, boardEdges: nextEdges });
    get().pushToast('Card removed from board', {
      tone: 'lost',
      durationMs: 5500,
      onUndo: () => {
        saveBoardState(prevCards, prevEdges);
        set({ boardCards: prevCards, boardEdges: prevEdges });
      },
    });
  },

  addBoardEdge: (from, to, label) => {
    if (from === to) return;
    const exists = get().boardEdges.some((e) => e.from === from && e.to === to);
    if (exists) return;
    const next = [...get().boardEdges, { id: `e-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`, from, to, label }];
    saveBoardState(get().boardCards, next);
    set({ boardEdges: next });
  },

  removeBoardEdge: (id) => {
    const next = get().boardEdges.filter((e) => e.id !== id);
    saveBoardState(get().boardCards, next);
    set({ boardEdges: next });
  },

  clearBoardWithUndo: () => {
    const prevCards = get().boardCards;
    const prevEdges = get().boardEdges;
    if (prevCards.length === 0) return;
    saveBoardState([], []);
    set({ boardCards: [], boardEdges: [] });
    get().pushToast(`Cleared ${prevCards.length} board items`, {
      tone: 'lost',
      durationMs: 6000,
      onUndo: () => {
        saveBoardState(prevCards, prevEdges);
        set({ boardCards: prevCards, boardEdges: prevEdges });
      },
    });
  },

  dismissQuery: (id) =>
    set((s) => ({
      dismissedIds: s.dismissedIds.includes(id) ? s.dismissedIds : [...s.dismissedIds, id],
    })),

  pushToast: (message, opts) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const durationMs = opts?.durationMs ?? 3600;
    const item: UndoToastItem = {
      id,
      message,
      tone: opts?.tone ?? 'neutral',
      durationMs,
      createdAt: Date.now(),
      onUndo: opts?.onUndo,
    };
    set((s) => ({ toasts: [...s.toasts.slice(-2), item] }));
    window.setTimeout(() => {
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
    }, durationMs);
  },

  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));

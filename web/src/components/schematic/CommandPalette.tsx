import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowRight, MagnifyingGlass, X } from '@phosphor-icons/react';
import { api } from '../../lib/api';
import { fuzzyScore, parseStructuredCommand, type ParsedCommandAction } from '../../lib/commandParser';
import { useArenaStore, type ScreenId } from '../../store/useArenaStore';

interface PaletteItem {
  id: string;
  group: string;
  label: string;
  hint?: string;
  shortcut?: string;
  action: ParsedCommandAction;
}

const SCREEN_COMMANDS: PaletteItem[] = [
  { id: 'nav-overview', group: 'Screens', label: 'Overview (Scrollytelling Story)', shortcut: 'G O', action: { type: 'navigate', screen: 'overview', label: 'Overview' } },
  { id: 'nav-arena', group: 'Screens', label: 'Arena (Leaderboard & Constellation)', shortcut: 'G A', action: { type: 'navigate', screen: 'arena', label: 'Arena' } },
  { id: 'nav-inspector', group: 'Screens', label: 'Query Inspector (Rank River & Loupe)', shortcut: 'G I', action: { type: 'navigate', screen: 'inspector', label: 'Query Inspector' } },
  { id: 'nav-chunking', group: 'Screens', label: 'Chunking Lab (Scrub & Landscape)', shortcut: 'G C', action: { type: 'navigate', screen: 'chunking', label: 'Chunking Lab' } },
  { id: 'nav-tradeoffs', group: 'Screens', label: 'Trade-Offs (Quality Landscape & Pareto)', shortcut: 'G T', action: { type: 'navigate', screen: 'tradeoffs', label: 'Trade-Offs' } },
  { id: 'nav-router', group: 'Screens', label: 'Router Lab (Live Inference & UMAP)', shortcut: 'G R', action: { type: 'navigate', screen: 'router', label: 'Router Lab' } },
  { id: 'nav-failures', group: 'Screens', label: 'Failure Atlas (6-Category Taxonomy)', shortcut: 'G F', action: { type: 'navigate', screen: 'failures', label: 'Failure Atlas' } },
  { id: 'nav-faithfulness', group: 'Screens', label: 'Faithfulness Lab (Validated Judge)', shortcut: 'G J', action: { type: 'navigate', screen: 'faithfulness', label: 'Faithfulness Lab' } },
  { id: 'nav-board', group: 'Screens', label: 'Investigation Board (Canvas & Notes)', shortcut: 'G B', action: { type: 'navigate', screen: 'notebook', label: 'Investigation Board' } },
  { id: 'nav-about', group: 'Screens', label: 'Methodology, Parity & Citations', shortcut: 'G M', action: { type: 'navigate', screen: 'about', label: 'Methodology' } },
  { id: 'nav-design', group: 'Screens', label: 'Design System Specimen (/design)', action: { type: 'navigate', screen: 'design', label: 'Design System' } },
];

const QUICK_ACTIONS: PaletteItem[] = [
  { id: 'act-cmp-fiqa', group: 'Actions', label: 'Compare BM25 vs Hybrid Z-Score on FiQA', hint: 'compare bm25 hybrid on fiqa', action: { type: 'compare', pipelineA: 'bm25_default', pipelineB: 'hybrid_zscore_bge', dataset: 'fiqa', label: 'Compare BM25 vs Hybrid on FiQA' } },
  { id: 'act-cmp-hp', group: 'Actions', label: 'Compare Hybrid Z-Score vs Rerank on HotpotQA', hint: 'compare hybrid rerank on hotpotqa', action: { type: 'compare', pipelineA: 'hybrid_zscore_bge', pipelineB: 'hybrid_rrf_bge_rerank', dataset: 'hotpotqa', label: 'Compare Hybrid vs Rerank on HotpotQA' } },
  { id: 'act-m-ndcg', group: 'Metrics', label: 'Set Arena metric to nDCG@10', action: { type: 'set_metric', metric: 'ndcg@10', label: 'Set metric nDCG@10' } },
  { id: 'act-m-rec', group: 'Metrics', label: 'Set Arena metric to Recall@10', action: { type: 'set_metric', metric: 'recall@10', label: 'Set metric Recall@10' } },
  { id: 'act-m-lat', group: 'Metrics', label: 'Set Arena metric to Latency p95 (ms)', action: { type: 'set_metric', metric: 'latency_p95_ms', label: 'Set metric Latency p95' } },
  { id: 'act-m-cost', group: 'Metrics', label: 'Set Arena metric to Cost / 10k queries', action: { type: 'set_metric', metric: 'cost_usd_per_10k', label: 'Set metric Cost' } },
  { id: 'act-ds-scifact', group: 'Datasets', label: 'Switch Arena dataset to SciFact', action: { type: 'set_dataset', dataset: 'scifact', label: 'Dataset SciFact' } },
  { id: 'act-ds-fiqa', group: 'Datasets', label: 'Switch Arena dataset to FiQA-2018', action: { type: 'set_dataset', dataset: 'fiqa', label: 'Dataset FiQA' } },
  { id: 'act-ds-hotpot', group: 'Datasets', label: 'Switch Arena dataset to HotpotQA', action: { type: 'set_dataset', dataset: 'hotpotqa', label: 'Dataset HotpotQA' } },
  { id: 'act-ds-qasper', group: 'Datasets', label: 'Switch Arena dataset to Qasper', action: { type: 'set_dataset', dataset: 'qasper', label: 'Dataset Qasper' } },
  { id: 'act-dim-0', group: 'Controls', label: 'Set Theme Dimmer to Paper (0%)', action: { type: 'set_dimmer', dimmer: 0, label: 'Paper theme' } },
  { id: 'act-dim-50', group: 'Controls', label: 'Set Theme Dimmer to Mid Slate (52%)', action: { type: 'set_dimmer', dimmer: 0.52, label: 'Mid Slate' } },
  { id: 'act-dim-100', group: 'Controls', label: 'Set Theme Dimmer to Slate (100%)', action: { type: 'set_dimmer', dimmer: 1, label: 'Slate theme' } },
  { id: 'act-stop', group: 'Controls', label: 'Toggle Stop Motion mode', action: { type: 'toggle_stop_motion', label: 'Toggle Stop Motion' } },
  { id: 'act-export', group: 'Actions', label: 'Export Investigation Board to JSON', action: { type: 'export_board', label: 'Export Board' } },
];

export const CommandPalette: React.FC = () => {
  const open = useArenaStore((s) => s.paletteOpen);
  const setOpen = useArenaStore((s) => s.setPaletteOpen);
  const setShortcutSheetOpen = useArenaStore((s) => s.setShortcutSheetOpen);
  const setScreen = useArenaStore((s) => s.setScreen);
  const setArenaParams = useArenaStore((s) => s.setArenaParams);
  const setDimmer = useArenaStore((s) => s.setDimmer);
  const stopMotion = useArenaStore((s) => s.stopMotion);
  const setStopMotion = useArenaStore((s) => s.setStopMotion);
  const openInInspector = useArenaStore((s) => s.openInInspector);
  const boardCards = useArenaStore((s) => s.boardCards);
  const boardEdges = useArenaStore((s) => s.boardEdges);
  const pushToast = useArenaStore((s) => s.pushToast);

  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const { data: pipelinesRes } = useQuery({
    queryKey: ['pipelines'],
    queryFn: api.pipelines,
    enabled: open,
  });

  // Global keyboard shortcuts: Ctrl+K, /, ?, Escape
  useEffect(() => {
    const isEditable = (el: EventTarget | null) => {
      if (!(el instanceof HTMLElement)) return false;
      const tag = el.tagName.toLowerCase();
      return tag === 'input' || tag === 'textarea' || tag === 'select' || el.isContentEditable;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setOpen(!useArenaStore.getState().paletteOpen);
        return;
      }
      if (isEditable(e.target)) return;
      if (e.key === '/') {
        e.preventDefault();
        setOpen(true);
      } else if (e.key === '?') {
        e.preventDefault();
        setShortcutSheetOpen(!useArenaStore.getState().shortcutSheetOpen);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [setOpen, setShortcutSheetOpen]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActiveIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const items = useMemo(() => {
    const list: PaletteItem[] = [...SCREEN_COMMANDS, ...QUICK_ACTIONS];
    const pipes = (pipelinesRes?.pipelines as Array<Record<string, string>> | undefined) ?? [];
    for (const p of pipes.slice(0, 12)) {
      list.push({
        id: `pipe-${p.id}`,
        group: 'Pipelines',
        label: `${p.display_name} (${p.id})`,
        hint: `Inspect in Arena`,
        action: { type: 'compare', pipelineA: p.id, pipelineB: 'hybrid_zscore_bge', dataset: 'macro', label: `Compare ${p.id} vs hybrid_zscore_bge` },
      });
    }

    const parsed = parseStructuredCommand(query);
    const out: PaletteItem[] = [];
    if (parsed) {
      out.push({
        id: 'parsed-direct',
        group: 'Run Command',
        label: parsed.label,
        hint: query.trim(),
        action: parsed,
      });
    }

    const scored = list
      .map((item) => ({
        item,
        score: Math.max(
          fuzzyScore(query, item.label),
          item.hint ? fuzzyScore(query, item.hint) : 0,
          fuzzyScore(query, item.group),
        ),
      }))
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 14)
      .map((x) => x.item);

    return [...out, ...scored];
  }, [query, pipelinesRes]);

  const execute = (action: ParsedCommandAction) => {
    setOpen(false);
    switch (action.type) {
      case 'navigate':
        setScreen(action.screen as ScreenId);
        break;
      case 'compare':
        setArenaParams({ dataset: action.dataset, comparePair: [action.pipelineA, action.pipelineB] });
        setScreen('arena');
        pushToast(`Comparing ${action.pipelineA} vs ${action.pipelineB} on ${action.dataset}`);
        break;
      case 'goto_query':
        openInInspector(action.dataset ?? 'hotpotqa', action.queryId);
        break;
      case 'set_metric':
        setArenaParams({ metric: action.metric });
        setScreen('arena');
        pushToast(`Metric set to ${action.metric}`);
        break;
      case 'set_dataset':
        setArenaParams({ dataset: action.dataset });
        setScreen('arena');
        pushToast(`Dataset set to ${action.dataset}`);
        break;
      case 'set_dimmer':
        setDimmer(action.dimmer);
        pushToast(`Theme dimmer set to ${Math.round(action.dimmer * 100)}%`);
        break;
      case 'toggle_stop_motion':
        setStopMotion(!stopMotion);
        pushToast(!stopMotion ? 'Motion stopped' : 'Motion enabled');
        break;
      case 'export_board': {
        const blob = new Blob([JSON.stringify({ cards: boardCards, edges: boardEdges }, null, 2)], {
          type: 'application/json',
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'ragarena-investigation-board.json';
        a.click();
        URL.revokeObjectURL(url);
        pushToast('Exported board JSON', { tone: 'found' });
        break;
      }
    }
  };

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
      data-testid="command-palette"
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/45 px-3 pt-16"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) setOpen(false);
      }}
    >
      <div className="w-full max-w-xl border border-[var(--rule-strong)] bg-[var(--bg-panel)]">
        {/* Search combobox input */}
        <div className="flex items-center gap-2 border-b border-[var(--rule-strong)] px-3 py-2.5">
          <MagnifyingGlass size={16} className="text-[var(--ink-3)]" aria-hidden="true" />
          <input
            ref={inputRef}
            role="combobox"
            aria-expanded="true"
            aria-controls="palette-listbox"
            aria-activedescendant={items[activeIdx]?.id}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                setOpen(false);
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setActiveIdx((i) => Math.min(items.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setActiveIdx((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter' && items[activeIdx]) {
                e.preventDefault();
                execute(items[activeIdx].action);
              }
            }}
            placeholder='Type a command: "compare bm25 hybrid on fiqa", "set metric recall@10", "dimmer 50"...'
            className="w-full bg-transparent font-mono-tech text-xs text-[var(--ink-1)] outline-none placeholder:text-[var(--ink-3)]"
          />
          <button
            type="button"
            aria-label="Close command palette"
            onClick={() => setOpen(false)}
            className="p-1 text-[var(--ink-3)] hover:text-[var(--ink-1)] cursor-pointer"
          >
            <X size={14} />
          </button>
        </div>

        {/* Grouped options listbox */}
        <ul
          id="palette-listbox"
          role="listbox"
          className="max-h-80 overflow-y-auto divide-y divide-[var(--rule)]"
        >
          {items.length === 0 ? (
            <li className="px-4 py-6 text-center font-mono-tech text-xs text-[var(--ink-3)]">
              No matching commands. Try &quot;compare bm25 hybrid on fiqa&quot; or &quot;set metric ndcg@10&quot;.
            </li>
          ) : (
            items.map((item, idx) => {
              const active = idx === activeIdx;
              return (
                <li
                  key={item.id}
                  id={item.id}
                  role="option"
                  aria-selected={active}
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => execute(item.action)}
                  className={`flex items-center justify-between gap-3 px-3 py-2 text-xs cursor-pointer ${
                    active ? 'bg-[var(--ink-1)] text-[var(--bg-paper)]' : 'text-[var(--ink-1)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <span
                      className={`mr-2 font-mono-tech text-[10px] uppercase ${
                        active ? 'opacity-75' : 'text-[var(--ink-3)]'
                      }`}
                    >
                      [{item.group}]
                    </span>
                    <span className="font-medium">{item.label}</span>
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5">
                    {item.shortcut && <kbd className="kbd-key">{item.shortcut}</kbd>}
                    <ArrowRight size={12} aria-hidden="true" />
                  </div>
                </li>
              );
            })
          )}
        </ul>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rule)] bg-[var(--bg-well)] px-3 py-1.5 font-mono-tech text-[10px] text-[var(--ink-3)]">
          <span>↑/↓ select · Enter execute · Esc close</span>
          <span>Try: compare bm25 hybrid on fiqa · dimmer 100</span>
        </div>
      </div>
    </div>
  );
};

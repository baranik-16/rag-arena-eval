import React, { useRef, useState } from 'react';
import {
  ArrowRight,
  CornersOut,
  DownloadSimple,
  LinkSimple,
  ListBullets,
  MapTrifold,
  Minus,
  Plus,
  Trash,
} from '@phosphor-icons/react';
import { useArenaStore, type BoardCard } from '../store/useArenaStore';
import {
  Button,
  EmptyPanel,
  EvidenceTag,
  Input,
  SegmentedControl,
} from '../components/schematic/SchematicPrimitives';

/**
 * F8 — Investigation Board (replaces Notebook).
 * Infinite pan/zoom canvas with draggable pinned cards (queries, pipelines, chunks, notes),
 * labelled hairline connectors, corner minimap, zoom-to-fit, keyboard-accessible List View,
 * Markdown/JSON/PNG export, and Undo-toast clear (zero hold-to-confirm).
 */
export const NotebookScreen: React.FC = () => {
  const cards = useArenaStore((s) => s.boardCards);
  const edges = useArenaStore((s) => s.boardEdges);
  const pinBoardCard = useArenaStore((s) => s.pinBoardCard);
  const moveBoardCard = useArenaStore((s) => s.moveBoardCard);
  const updateBoardCardNote = useArenaStore((s) => s.updateBoardCardNote);
  const removeBoardCard = useArenaStore((s) => s.removeBoardCard);
  const addBoardEdge = useArenaStore((s) => s.addBoardEdge);
  const removeBoardEdge = useArenaStore((s) => s.removeBoardEdge);
  const clearBoardWithUndo = useArenaStore((s) => s.clearBoardWithUndo);
  const openInInspector = useArenaStore((s) => s.openInInspector);
  const setScreen = useArenaStore((s) => s.setScreen);
  const pushToast = useArenaStore((s) => s.pushToast);

  const [mode, setMode] = useState<'canvas' | 'list'>('canvas');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [showMinimap, setShowMinimap] = useState(true);
  const [connectFrom, setConnectFrom] = useState<string | null>(null);
  const [edgeLabel, setEdgeLabel] = useState('causes / relates to');

  const panDragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const cardDragRef = useRef<{ id: string; startX: number; startY: number; origX: number; origY: number } | null>(null);

  const addNoteCard = () => {
    const id = `note:${Date.now()}`;
    pinBoardCard({
      id,
      kind: 'note',
      title: `Observation #${cards.length + 1}`,
      subtitle: 'MANUAL NOTE',
      note: 'Record hypothesis, failure mode link, or parameter takeaway.',
    });
    pushToast('Added note card to board', { tone: 'found' });
  };

  const zoomToFit = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const exportJson = () => {
    const blob = new Blob([JSON.stringify({ cards, edges }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ragarena-investigation-board.json';
    a.click();
    URL.revokeObjectURL(url);
    pushToast('Exported board JSON', { tone: 'found' });
  };

  const exportMarkdown = () => {
    const lines = [
      '# RAG Arena — Investigation Board Export',
      '',
      '## Cards',
      ...cards.map(
        (c) => `- **[${c.kind.toUpperCase()}] ${c.title}** (${c.subtitle})${c.note ? `\n  > ${c.note}` : ''}`,
      ),
      '',
      '## Connections',
      ...edges.map((e) => {
        const a = cards.find((c) => c.id === e.from)?.title ?? e.from;
        const b = cards.find((c) => c.id === e.to)?.title ?? e.to;
        return `- ${a} — *${e.label}* → ${b}`;
      }),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ragarena-investigation-board.md';
    a.click();
    URL.revokeObjectURL(url);
    pushToast('Exported board Markdown', { tone: 'found' });
  };

  const exportPng = () => {
    const canvas = document.createElement('canvas');
    canvas.width = 1200;
    canvas.height = 760;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#faf8f4';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Draw edges
    ctx.strokeStyle = '#4a5058';
    ctx.lineWidth = 1.5;
    edges.forEach((e) => {
      const a = cards.find((c) => c.id === e.from);
      const b = cards.find((c) => c.id === e.to);
      if (!a || !b) return;
      ctx.beginPath();
      ctx.moveTo(a.x + 130, a.y + 60);
      ctx.lineTo(b.x + 130, b.y + 60);
      ctx.stroke();
    });

    // Draw cards
    cards.forEach((c) => {
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#22262c';
      ctx.lineWidth = 1.2;
      ctx.fillRect(c.x, c.y, 260, 120);
      ctx.strokeRect(c.x, c.y, 260, 120);
      ctx.fillStyle = '#1c2026';
      ctx.font = 'bold 12px monospace';
      ctx.fillText(c.title.slice(0, 32), c.x + 10, c.y + 24);
      ctx.fillStyle = '#555b64';
      ctx.font = '11px monospace';
      ctx.fillText(c.subtitle.slice(0, 34), c.x + 10, c.y + 44);
      if (c.note) ctx.fillText(c.note.slice(0, 34), c.x + 10, c.y + 70);
    });

    const a = document.createElement('a');
    a.href = canvas.toDataURL('image/png');
    a.download = 'ragarena-investigation-board.png';
    a.click();
    pushToast('Exported board PNG', { tone: 'found' });
  };

  const handleConnectClick = (card: BoardCard) => {
    if (!connectFrom) {
      setConnectFrom(card.id);
      pushToast(`Select target card to connect from "${card.title.slice(0, 24)}"`);
    } else if (connectFrom === card.id) {
      setConnectFrom(null);
    } else {
      addBoardEdge(connectFrom, card.id, edgeLabel || 'relates to');
      setConnectFrom(null);
      pushToast('Connected cards', { tone: 'found' });
    }
  };

  return (
    <div className="space-y-4 pb-10">
      <header className="flex flex-col justify-between gap-3 border-b border-[var(--rule-strong)] pb-4 md:flex-row md:items-end">
        <div>
          <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
            Investigation Board (F8) · Infinite Pan/Zoom Canvas · Undo-Toast Clear
          </p>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Investigation Board</h1>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <SegmentedControl
            ariaLabel="Board view mode"
            value={mode}
            onChange={setMode}
            options={[
              { value: 'canvas', label: 'Canvas' },
              { value: 'list', label: 'Keyboard List' },
            ]}
          />
          <Button size="sm" variant="primary" onClick={addNoteCard} data-testid="board-add-note">
            <Plus size={13} />
            <span>Add note</span>
          </Button>
          <Button size="sm" variant="secondary" disabled={cards.length === 0} onClick={exportMarkdown}>
            <DownloadSimple size={13} />
            <span>MD</span>
          </Button>
          <Button size="sm" variant="secondary" disabled={cards.length === 0} onClick={exportJson}>
            <span>JSON</span>
          </Button>
          <Button size="sm" variant="secondary" disabled={cards.length === 0} onClick={exportPng}>
            <span>PNG</span>
          </Button>
          <Button
            size="sm"
            variant="danger"
            disabled={cards.length === 0}
            onClick={clearBoardWithUndo}
            data-testid="board-clear-btn"
          >
            <Trash size={13} />
            <span>Clear ({cards.length})</span>
          </Button>
        </div>
      </header>

      {/* Connector Label Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border border-[var(--rule)] bg-[var(--bg-well)] px-3 py-2 text-xs">
        <div className="flex items-center gap-2">
          <LinkSimple size={14} aria-hidden="true" />
          <label htmlFor="edge-label-input" className="font-mono-tech text-[11px] text-[var(--ink-2)]">
            Connector label:
          </label>
          <Input
            id="edge-label-input"
            value={edgeLabel}
            onChange={(e) => setEdgeLabel(e.target.value)}
            className="!min-h-[30px] !w-48"
          />
          {connectFrom && (
            <span className="font-mono-tech text-[11px] text-[var(--pen-dense)]">
              Connecting from {connectFrom.slice(0, 14)}… (click another card or{' '}
              <button type="button" onClick={() => setConnectFrom(null)} className="underline cursor-pointer">
                cancel
              </button>
              )
            </span>
          )}
        </div>
        <span className="font-mono-tech text-[11px] text-[var(--ink-3)]">
          {cards.length} cards · {edges.length} edges
        </span>
      </div>

      {cards.length === 0 ? (
        <EmptyPanel
          title="Investigation board is empty"
          description="Pin queries from the Query Inspector, pin pipelines from the Arena, or click Add Note to start mapping failure causes."
          actionLabel="Open Query Inspector"
          onAction={() => setScreen('inspector')}
        />
      ) : mode === 'list' ? (
        /* ==================== KEYBOARD-ACCESSIBLE LIST VIEW ==================== */
        <div className="space-y-3" data-testid="board-list-view">
          <div className="grid gap-3 md:grid-cols-2">
            {cards.map((c) => (
              <div key={c.id} className="border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-3.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">
                    [{c.kind}] {c.subtitle}
                  </span>
                  <div className="flex items-center gap-1">
                    <Button size="sm" variant="ghost" onClick={() => handleConnectClick(c)}>
                      <LinkSimple size={13} />
                      <span>{connectFrom === c.id ? 'Source' : 'Connect'}</span>
                    </Button>
                    <button
                      type="button"
                      aria-label={`Remove ${c.title}`}
                      onClick={() => removeBoardCard(c.id)}
                      className="p-1.5 text-[var(--ink-3)] hover:text-[var(--signal-lost)] cursor-pointer"
                    >
                      <Trash size={14} />
                    </button>
                  </div>
                </div>
                <p className="mt-1.5 font-display text-sm font-bold text-[var(--ink-1)]">{c.title}</p>
                {c.failure && (
                  <div className="mt-1">
                    <EvidenceTag found={c.failure === 'success'} label={c.failure} />
                  </div>
                )}
                <textarea
                  rows={2}
                  aria-label={`Note for ${c.title}`}
                  value={c.note}
                  onChange={(e) => updateBoardCardNote(c.id, e.target.value)}
                  placeholder="Write investigation note..."
                  className="mt-2 w-full border border-[var(--rule)] bg-[var(--bg-well)] p-2 font-mono-tech text-xs text-[var(--ink-1)]"
                />
                {c.kind === 'query' && c.dataset && c.refId && (
                  <div className="mt-2 flex justify-end">
                    <Button size="sm" variant="secondary" onClick={() => openInInspector(c.dataset!, c.refId)}>
                      <span>Inspect Query</span>
                      <ArrowRight size={12} />
                    </Button>
                  </div>
                )}
              </div>
            ))}
          </div>

          {edges.length > 0 && (
            <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3 font-mono-tech text-xs">
              <p className="text-[10px] uppercase text-[var(--ink-3)]">Connections</p>
              <ul className="mt-1.5 space-y-1">
                {edges.map((e) => (
                  <li key={e.id} className="flex items-center justify-between">
                    <span>
                      {cards.find((c) => c.id === e.from)?.title.slice(0, 28)} — <strong>{e.label}</strong> →{' '}
                      {cards.find((c) => c.id === e.to)?.title.slice(0, 28)}
                    </span>
                    <button
                      type="button"
                      onClick={() => removeBoardEdge(e.id)}
                      className="text-[var(--signal-lost)] underline cursor-pointer"
                    >
                      remove
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      ) : (
        /* ==================== INFINITE PAN/ZOOM CANVAS (tldraw-inspired chrome) ==================== */
        <div
          className="relative h-[580px] w-full overflow-hidden border border-[var(--rule-strong)] bg-[var(--bg-well)] select-none"
          style={{
            backgroundImage: 'radial-gradient(var(--rule-strong) 1px, transparent 1px)',
            backgroundSize: `${Math.round(24 * zoom)}px ${Math.round(24 * zoom)}px`,
            backgroundPosition: `${pan.x}px ${pan.y}px`,
          }}
          onPointerDown={(e) => {
            if (e.target !== e.currentTarget) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            panDragRef.current = { startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
          }}
          onPointerMove={(e) => {
            if (panDragRef.current) {
              setPan({
                x: panDragRef.current.origX + (e.clientX - panDragRef.current.startX),
                y: panDragRef.current.origY + (e.clientY - panDragRef.current.startY),
              });
            } else if (cardDragRef.current) {
              const cd = cardDragRef.current;
              moveBoardCard(
                cd.id,
                cd.origX + (e.clientX - cd.startX) / zoom,
                cd.origY + (e.clientY - cd.startY) / zoom,
              );
            }
          }}
          onPointerUp={() => {
            panDragRef.current = null;
            cardDragRef.current = null;
          }}
          onWheel={(e) => {
            if (e.ctrlKey || e.metaKey) {
              e.preventDefault();
              setZoom((z) => Math.max(0.4, Math.min(2, Number((z - e.deltaY * 0.001).toFixed(2)))));
            }
          }}
        >
          {/* Transformed World Layer */}
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transformOrigin: '0 0',
            }}
            className="pointer-events-none absolute inset-0"
          >
            {/* SVG Edges Layer */}
            <svg className="overflow-visible absolute top-0 left-0 h-1 w-1" aria-hidden="true">
              {edges.map((e) => {
                const a = cards.find((c) => c.id === e.from);
                const b = cards.find((c) => c.id === e.to);
                if (!a || !b) return null;
                const x1 = a.x + 140;
                const y1 = a.y + 70;
                const x2 = b.x + 140;
                const y2 = b.y + 70;
                const mx = (x1 + x2) / 2;
                const my = (y1 + y2) / 2;
                return (
                  <g key={e.id}>
                    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="4 3" />
                    <rect x={mx - 48} y={my - 9} width={96} height={18} fill="var(--bg-panel)" stroke="var(--rule-strong)" />
                    <text x={mx} y={my + 3} textAnchor="middle" fill="var(--ink-1)" fontFamily="var(--font-mono)" fontSize={9.5}>
                      {e.label.slice(0, 14)}
                    </text>
                  </g>
                );
              })}
            </svg>

            {/* Draggable Pinned Cards */}
            {cards.map((c) => (
              <div
                key={c.id}
                style={{ left: c.x, top: c.y, width: 280 }}
                className={`pointer-events-auto absolute border bg-[var(--bg-panel)] p-3 text-xs ${
                  connectFrom === c.id ? 'border-2 border-[var(--pen-dense)]' : 'border-[var(--rule-strong)]'
                }`}
              >
                <div
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    (e.currentTarget.closest('[class*="overflow-hidden"]') as HTMLElement | null)?.setPointerCapture?.(e.pointerId);
                    cardDragRef.current = { id: c.id, startX: e.clientX, startY: e.clientY, origX: c.x, origY: c.y };
                  }}
                  className="mb-1.5 flex cursor-grab items-center justify-between border-b border-[var(--rule)] pb-1 font-mono-tech text-[10px] text-[var(--ink-3)] active:cursor-grabbing"
                >
                  <span className="truncate uppercase">[{c.kind}] {c.subtitle}</span>
                  <div className="flex items-center gap-1" onPointerDown={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      title="Connect card"
                      onClick={() => handleConnectClick(c)}
                      className="p-0.5 hover:text-[var(--ink-1)] cursor-pointer"
                    >
                      <LinkSimple size={13} />
                    </button>
                    <button
                      type="button"
                      title="Remove card"
                      onClick={() => removeBoardCard(c.id)}
                      className="p-0.5 hover:text-[var(--signal-lost)] cursor-pointer"
                    >
                      <Trash size={13} />
                    </button>
                  </div>
                </div>
                <p className="line-clamp-2 font-display text-sm font-bold text-[var(--ink-1)]">{c.title}</p>
                <textarea
                  rows={2}
                  aria-label={`Note for ${c.title}`}
                  value={c.note}
                  onPointerDown={(e) => e.stopPropagation()}
                  onChange={(e) => updateBoardCardNote(c.id, e.target.value)}
                  placeholder="Add note..."
                  className="mt-2 w-full border border-[var(--rule)] bg-[var(--bg-well)] p-1.5 font-mono-tech text-[11px] text-[var(--ink-1)]"
                />
              </div>
            ))}
          </div>

          {/* Bottom-Left Zoom + Minimap Chrome (tldraw-style crisp hairline toolbar) */}
          <div className="absolute bottom-3 left-3 z-20 flex flex-col gap-2">
            {showMinimap && (
              <div className="h-24 w-36 border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-1">
                <svg viewBox="0 0 1200 760" className="h-full w-full" aria-label="Board minimap">
                  {cards.map((c) => (
                    <rect key={c.id} x={c.x} y={c.y} width={220} height={100} fill="var(--ink-2)" />
                  ))}
                  <rect
                    x={-pan.x / zoom}
                    y={-pan.y / zoom}
                    width={900 / zoom}
                    height={560 / zoom}
                    fill="none"
                    stroke="var(--pen-dense)"
                    strokeWidth={16}
                  />
                </svg>
              </div>
            )}
            <div className="inline-flex items-center border border-[var(--rule-strong)] bg-[var(--bg-panel)] font-mono-tech text-[11px]">
              <button
                type="button"
                aria-label="Zoom out"
                onClick={() => setZoom((z) => Math.max(0.4, Number((z - 0.15).toFixed(2))))}
                className="flex h-8 w-8 items-center justify-center hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <Minus size={13} />
              </button>
              <span className="border-x border-[var(--rule)] px-2">{Math.round(zoom * 100)}%</span>
              <button
                type="button"
                aria-label="Zoom in"
                onClick={() => setZoom((z) => Math.min(2, Number((z + 0.15).toFixed(2))))}
                className="flex h-8 w-8 items-center justify-center hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <Plus size={13} />
              </button>
              <button
                type="button"
                aria-label="Zoom to fit"
                title="Zoom to fit"
                onClick={zoomToFit}
                className="flex h-8 w-8 items-center justify-center border-l border-[var(--rule)] hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <CornersOut size={13} />
              </button>
              <button
                type="button"
                aria-label="Toggle minimap"
                title="Toggle minimap"
                onClick={() => setShowMinimap((v) => !v)}
                className="flex h-8 w-8 items-center justify-center border-l border-[var(--rule)] hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <MapTrifold size={13} />
              </button>
              <button
                type="button"
                aria-label="Switch to keyboard list view"
                title="Keyboard list view"
                onClick={() => setMode('list')}
                className="flex h-8 w-8 items-center justify-center border-l border-[var(--rule)] hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <ListBullets size={13} />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

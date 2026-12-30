import React from 'react';
import { useArenaStore } from '../store/useArenaStore';
import { Button, EmptyPanel, FigureFrame, Sidenote } from '../components/schematic/SchematicPrimitives';

export const NotebookScreen: React.FC = () => {
  const cards = useArenaStore((s) => s.boardCards);
  const clearBoardWithUndo = useArenaStore((s) => s.clearBoardWithUndo);
  const setScreen = useArenaStore((s) => s.setScreen);

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Investigation Board (F8) · Local Persistence
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Investigation Board</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 9"
        title="Pinned Evidence & Notes"
        caption="Infinite pan/zoom board with draggable cards, labelled connectors, minimap, and keyboard list view (completed in Phase R5)."
        sidenote={
          <Sidenote index="1" title="Safe Clear">
            Clearing the board uses an Undo toast with a 6-second countdown rather than hold-to-confirm.
          </Sidenote>
        }
        actions={
          <Button variant="danger" disabled={cards.length === 0} onClick={clearBoardWithUndo}>
            Clear board ({cards.length})
          </Button>
        }
      >
        {cards.length === 0 ? (
          <EmptyPanel
            title="Board has no pinned cards"
            description="Pin queries, pipelines, or chunks from the Arena or Query Inspector to organize findings here."
            actionLabel="Open Query Inspector"
            onAction={() => setScreen('inspector')}
          />
        ) : (
          <div className="space-y-2">
            {cards.map((c) => (
              <div key={c.id} className="border border-[var(--rule)] bg-[var(--bg-well)] p-3 text-xs">
                <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">{c.kind} · {c.subtitle}</div>
                <div className="mt-1 font-medium text-[var(--ink-1)]">{c.title}</div>
              </div>
            ))}
          </div>
        )}
      </FigureFrame>
    </div>
  );
};

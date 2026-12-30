import React from 'react';
import { ArrowRight, Download, Trash2 } from 'lucide-react';
import { useArenaStore } from '../store/useArenaStore';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon } from '../components/ui/Icon';
import { HoldButton } from '../components/ui/InteractivePrimitives';
import { MaskReveal } from '../components/ui/MaskReveal';
import { Button, Card, EmptyState, EvidenceBadge } from '../components/ui/Primitives';

export const NotebookScreen: React.FC = () => {
  const bookmarks = useArenaStore((s) => s.bookmarks);
  const updateBookmarkNote = useArenaStore((s) => s.updateBookmarkNote);
  const removeBookmark = useArenaStore((s) => s.removeBookmark);
  const clearBookmarks = useArenaStore((s) => s.clearBookmarks);
  const openInInspector = useArenaStore((s) => s.openInInspector);
  const setScreen = useArenaStore((s) => s.setScreen);
  const pushToast = useArenaStore((s) => s.pushToast);

  const exportNotebook = () => {
    const blob = new Blob([JSON.stringify(bookmarks, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ragarena-notebook.json';
    a.click();
    URL.revokeObjectURL(url);
    pushToast('Exported notebook JSON', 'success');
  };

  return (
    <div className="space-y-6 pb-10">
      <MaskReveal>
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-3)]">
              Local Research Scratchpad · Stored in Browser
            </p>
            <DecodeText
              as="h1"
              text="Research Notebook"
              durationMs={700}
              className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl"
            />
            <p className="mt-1 text-sm text-[var(--ink-2)]">
              Queries bookmarked from the Query Inspector with your diagnostic notes. Hold to clear safely.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <Button variant="secondary" disabled={bookmarks.length === 0} onClick={exportNotebook}>
              <Icon icon={Download} size={16} />
              <span>Export JSON</span>
            </Button>
            <HoldButton
              label="Hold to clear all"
              holdingLabel="Keep holding to clear…"
              disabled={bookmarks.length === 0}
              onConfirm={() => {
                clearBookmarks();
                pushToast('Notebook cleared', 'warning');
              }}
              data-testid="hold-clear-notebook"
            />
          </div>
        </div>
      </MaskReveal>

      {bookmarks.length === 0 ? (
        <EmptyState
          title="Your notebook is empty"
          description="Bookmark interesting retrieval misses, multi-hop partials, or chunk splits in the Query Inspector to annotate and export them here."
          actionLabel="Open Query Inspector"
          onAction={() => setScreen('inspector')}
        />
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {bookmarks.map((bm) => (
            <Card key={bm.id} className="flex flex-col justify-between space-y-3">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono-code text-xs uppercase text-[var(--ink-3)]">{bm.dataset}</span>
                    <EvidenceBadge
                      found={bm.primary_failure === 'success'}
                      label={bm.primary_failure.replace(/_/g, ' ')}
                    />
                  </div>
                  <button
                    type="button"
                    aria-label="Remove bookmark"
                    onClick={() => {
                      removeBookmark(bm.id);
                      pushToast('Bookmark removed');
                    }}
                    className="rounded-lg p-2 text-[var(--ink-3)] hover:bg-[var(--ev-missed-bg)] hover:text-[var(--ev-missed)] cursor-pointer"
                  >
                    <Icon icon={Trash2} size={16} />
                  </button>
                </div>

                <p className="mt-2 text-sm font-semibold text-[var(--ink-1)]">{bm.query_label}</p>
                <p className="mt-0.5 font-mono-code text-[11px] text-[var(--ink-3)]">{bm.query_id}</p>

                <label htmlFor={`note-${bm.id}`} className="mt-3 block text-[11px] font-medium text-[var(--ink-3)]">
                  Research note
                </label>
                <textarea
                  id={`note-${bm.id}`}
                  rows={3}
                  value={bm.note}
                  onChange={(e) => updateBookmarkNote(bm.id, e.target.value)}
                  placeholder="Write observations about why this query succeeded or failed…"
                  className="mt-1 w-full rounded-xl bg-[var(--bg-surface-2)] p-2.5 text-xs text-[var(--ink-1)] alpha-border"
                />
              </div>

              <div className="flex items-center justify-between pt-1">
                <span className="text-[11px] text-[var(--ink-3)]">
                  Saved {new Date(bm.created_at).toLocaleDateString()}
                </span>
                <Button size="sm" variant="secondary" onClick={() => openInInspector(bm.dataset, bm.query_id)}>
                  <span>Open query</span>
                  <Icon icon={ArrowRight} size={16} />
                </Button>
              </div>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
};

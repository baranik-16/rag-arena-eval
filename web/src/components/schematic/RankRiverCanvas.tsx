import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play } from '@phosphor-icons/react';
import { useArenaStore } from '../../store/useArenaStore';
import { ChartWithTableToggle } from './ChartKit';
import { Button } from './SchematicPrimitives';

export interface RankStrand {
  doc_id: string;
  is_gold: boolean;
  ranks: Array<number | null>; // 4 stages: BM25, Dense, Fusion, Rerank
  dropped_at: string | null;
}

export interface RankRiverCanvasProps {
  stageLabels: string[];
  strands: RankStrand[];
  selectedDocId: string | null;
  onSelectDoc: (docId: string) => void;
}

const CANVAS_W = 680;
const CANVAS_H = 260;
const CANVAS_PAD = { top: 34, right: 72, bottom: 26, left: 52 };

function yForRank(rank: number | null): number {
  if (rank === null) return CANVAS_H - 20;
  const clamped = Math.min(rank, 15);
  return CANVAS_PAD.top + ((clamped - 1) / 14) * (CANVAS_H - CANVAS_PAD.top - 52);
}

/**
 * F3 — HTML5 Canvas Rank River with time scrubber replay, gold strand highlighting,
 * explicit "DROPPED HERE" markers, click-to-inspect strands, and static table fallback.
 */
export const RankRiverCanvas: React.FC<RankRiverCanvasProps> = ({
  stageLabels,
  strands,
  selectedDocId,
  onSelectDoc,
}) => {
  const stopMotion = useArenaStore((s) => s.stopMotion);
  const dimmer = useArenaStore((s) => s.dimmer);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [progress, setProgress] = useState(1.0);
  const [playing, setPlaying] = useState(false);

  const stageXs = useMemo(
    () =>
      stageLabels.map(
        (_, i) =>
          CANVAS_PAD.left +
          (i * (CANVAS_W - CANVAS_PAD.left - CANVAS_PAD.right)) / Math.max(1, stageLabels.length - 1),
      ),
    [stageLabels],
  );

  // Playback loop (honours Stop Motion)
  useEffect(() => {
    if (!playing || stopMotion) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      setProgress((prev) => {
        const next = prev + dt * 0.45;
        if (next >= 1) {
          setPlaying(false);
          return 1;
        }
        return next;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, stopMotion]);

  // Draw Canvas whenever strands, progress, selection, or dimmer changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = CANVAS_W * dpr;
    canvas.height = CANVAS_H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const styles = getComputedStyle(document.documentElement);
    const bgPaper = styles.getPropertyValue('--bg-paper').trim() || '#faf8f4';
    const ink1 = styles.getPropertyValue('--ink-1').trim() || '#1c2026';
    const ink3 = styles.getPropertyValue('--ink-3').trim() || '#6c727a';
    const rule = styles.getPropertyValue('--rule').trim() || '#d4d0c8';
    const foundCol = styles.getPropertyValue('--signal-found').trim() || '#1f8a52';
    const lostCol = styles.getPropertyValue('--signal-lost').trim() || '#c23b2b';

    ctx.fillStyle = bgPaper;
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

    // Vertical stage rules & headers
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    stageLabels.forEach((lbl, idx) => {
      const x = stageXs[idx];
      ctx.strokeStyle = rule;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x, CANVAS_PAD.top - 8);
      ctx.lineTo(x, CANVAS_H - 14);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = ink1;
      ctx.fillText(lbl, x, 16);
    });

    // Top-10 cutoff horizontal reference rule
    const yCut = yForRank(10) + 6;
    ctx.strokeStyle = lostCol;
    ctx.globalAlpha = 0.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(CANVAS_PAD.left - 24, yCut);
    ctx.lineTo(CANVAS_W - CANVAS_PAD.right + 24, yCut);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    ctx.fillStyle = lostCol;
    ctx.textAlign = 'right';
    ctx.font = '500 9px "IBM Plex Mono", monospace';
    ctx.fillText('TOP-10 CUTOFF', CANVAS_W - CANVAS_PAD.right + 20, yCut - 4);

    // Draw non-gold first, then gold strands on top
    const ordered = [...strands.slice(0, 10)].sort((a, b) => Number(a.is_gold) - Number(b.is_gold));
    const maxSeg = Math.max(1, stageLabels.length - 1);
    const activeStagePos = progress * maxSeg;

    ordered.forEach((st) => {
      const pts = st.ranks.map((r, i) => ({ x: stageXs[i], y: yForRank(r), rank: r }));
      const isSel = st.doc_id === selectedDocId;

      ctx.strokeStyle = st.is_gold ? foundCol : ink3;
      ctx.lineWidth = isSel ? 3.2 : st.is_gold ? 2.4 : 1.0;
      ctx.globalAlpha = st.is_gold || isSel ? 0.96 : 0.35;
      if (!st.is_gold) ctx.setLineDash([3, 3]);

      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 0; i < pts.length - 1; i++) {
        if (i >= activeStagePos) break;
        const p0 = pts[i];
        const p1 = pts[i + 1];
        const frac = Math.min(1, activeStagePos - i);
        const mx = (p0.x + p1.x) / 2;
        if (frac >= 0.999) {
          ctx.bezierCurveTo(mx, p0.y, mx, p1.y, p1.x, p1.y);
        } else {
          // Partial cubic sample up to frac
          const steps = 12;
          for (let s = 1; s <= steps; s++) {
            const t = (frac * s) / steps;
            const u = 1 - t;
            const cx = u * u * u * p0.x + 3 * u * u * t * mx + 3 * u * t * t * mx + t * t * t * p1.x;
            const cy = u * u * u * p0.y + 3 * u * u * t * p0.y + 3 * u * t * t * p1.y + t * t * t * p1.y;
            ctx.lineTo(cx, cy);
          }
        }
      }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;

      // Stage nodes + rank labels + "DROPPED HERE" marker for lost gold evidence
      pts.forEach((pt, idx) => {
        if (idx > activeStagePos + 0.05) return;
        const isDrop = st.is_gold && (pt.rank === null || pt.rank > 10);
        ctx.fillStyle = isDrop ? lostCol : st.is_gold ? foundCol : ink3;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, isSel ? 5.5 : st.is_gold ? 4.5 : 2.5, 0, Math.PI * 2);
        ctx.fill();

        if (st.is_gold) {
          ctx.font = '600 9.5px "IBM Plex Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillStyle = isDrop ? lostCol : foundCol;
          ctx.fillText(pt.rank ? `#${pt.rank}` : 'MISS', pt.x, pt.y - 8);
          if (isDrop) {
            ctx.strokeStyle = lostCol;
            ctx.lineWidth = 1.2;
            ctx.strokeRect(pt.x - 36, pt.y + 6, 72, 14);
            ctx.fillStyle = bgPaper;
            ctx.fillRect(pt.x - 35.5, pt.y + 6.5, 71, 13);
            ctx.fillStyle = lostCol;
            ctx.font = '600 8px "IBM Plex Mono", monospace';
            ctx.fillText('DROPPED HERE', pt.x, pt.y + 16);
          }
        }
      });
    });
  }, [strands, stageLabels, progress, selectedDocId, dimmer, stageXs]);

  // Hit-test click on canvas to select nearest strand
  const onCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * CANVAS_W;
    const my = ((e.clientY - rect.top) / rect.height) * CANVAS_H;
    let bestDoc: string | null = null;
    let bestDist = 28;
    for (const st of strands.slice(0, 10)) {
      st.ranks.forEach((r, idx) => {
        const d = Math.hypot(stageXs[idx] - mx, yForRank(r) - my);
        if (d < bestDist) {
          bestDist = d;
          bestDoc = st.doc_id;
        }
      });
    }
    if (bestDoc) onSelectDoc(bestDoc);
  };

  const goldCount = strands.filter((s) => s.is_gold).length;

  const plot = (
    <div className="space-y-2.5">
      {/* Time scrubber replay controls */}
      <div className="flex flex-wrap items-center justify-between gap-2 border border-[var(--rule)] bg-[var(--bg-well)] px-2.5 py-1.5 font-mono-tech text-[11px]">
        <div className="flex items-center gap-2">
          <Button
            size="sm"
            variant="secondary"
            disabled={stopMotion}
            onClick={() => {
              if (progress >= 0.99) setProgress(0);
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause size={12} /> : <Play size={12} />}
            <span>{stopMotion ? 'Static (motion off)' : playing ? 'Pause' : 'Replay sort'}</span>
          </Button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={progress}
            onChange={(e) => {
              setPlaying(false);
              setProgress(Number(e.target.value));
            }}
            aria-label="Rank river stage timeline scrubber"
            className="w-32 cursor-ew-resize accent-[var(--ink-1)]"
          />
          <span className="text-[var(--ink-3)]">{Math.round(progress * 100)}%</span>
        </div>
        <span className="text-[var(--ink-3)]">Click any strand or button below to open passage</span>
      </div>

      <div className="w-full overflow-x-auto border border-[var(--rule)] bg-[var(--bg-paper)]">
        <canvas
          ref={canvasRef}
          onClick={onCanvasClick}
          style={{ width: '100%', minWidth: 480, height: 'auto', aspectRatio: `${CANVAS_W} / ${CANVAS_H}` }}
          className="block cursor-pointer"
        />
      </div>

      {/* Keyboard-accessible strand selector buttons */}
      <div className="flex flex-wrap gap-1.5">
        {strands.slice(0, 8).map((st) => (
          <button
            key={st.doc_id}
            type="button"
            onClick={() => onSelectDoc(st.doc_id)}
            className={`border px-2 py-1 font-mono-tech text-[10px] cursor-pointer ${
              st.doc_id === selectedDocId
                ? 'border-[var(--ink-1)] bg-[var(--ink-1)] text-[var(--bg-paper)] font-semibold'
                : st.is_gold
                  ? 'border-[var(--signal-found)] bg-[var(--signal-found-tint)] text-[var(--signal-found)]'
                  : 'border-[var(--rule)] bg-[var(--bg-well)] text-[var(--ink-2)]'
            }`}
          >
            {st.is_gold ? '★ ' : ''}
            {st.doc_id.slice(0, 14)}
            {st.dropped_at ? ` (dropped: ${st.dropped_at})` : ''}
          </button>
        ))}
      </div>
    </div>
  );

  const table = (
    <table className="w-full border-collapse text-left font-mono-tech text-xs">
      <thead>
        <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
          <th className="py-1.5 pr-3">Document ID</th>
          <th className="py-1.5 pr-3">Gold</th>
          {stageLabels.map((lbl) => (
            <th key={lbl} className="py-1.5 pr-3">{lbl}</th>
          ))}
          <th className="py-1.5">Status</th>
        </tr>
      </thead>
      <tbody>
        {strands.map((st) => (
          <tr
            key={st.doc_id}
            onClick={() => onSelectDoc(st.doc_id)}
            className="border-b border-[var(--rule)] hover:bg-[var(--bg-hover)] cursor-pointer"
          >
            <td className="py-1.5 pr-3 font-medium">{st.doc_id}</td>
            <td className="py-1.5 pr-3">{st.is_gold ? 'GOLD' : '—'}</td>
            {st.ranks.map((r, i) => (
              <td key={i} className="py-1.5 pr-3">{r ?? 'miss'}</td>
            ))}
            <td className="py-1.5">{st.dropped_at ? `Dropped at ${st.dropped_at}` : st.is_gold ? 'Retained' : 'Distractor'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );

  return (
    <ChartWithTableToggle
      ariaLabel={`Rank river across ${stageLabels.join(', ')} for ${strands.length} documents (${goldCount} gold evidence)`}
      plot={plot}
      table={table}
      defaultMode={stopMotion ? 'table' : 'plot'}
    />
  );
};

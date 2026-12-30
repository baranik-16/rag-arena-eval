import React, { useState } from 'react';
import { ChartBar, Table } from '@phosphor-icons/react';
import { EstimateBadge } from './SchematicPrimitives';

/* ==========================================================================
   Shared Schematic Chart Kit:
   - Outward hairline tick axes (Observable Plot style)
   - Explicit "measured vs dashed estimated" legend strip
   - Accessible Plot / Static Table view switcher
   ========================================================================== */

export const TickAxisX: React.FC<{
  ticks: Array<{ pos: number; label: string }>;
  y: number;
  xStart: number;
  xEnd: number;
  axisLabel?: string;
}> = ({ ticks, y, xStart, xEnd, axisLabel }) => (
  <g aria-hidden="true">
    <line x1={xStart} y1={y} x2={xEnd} y2={y} stroke="var(--rule-strong)" strokeWidth={1} />
    {ticks.map((t, i) => (
      <g key={i} transform={`translate(${t.pos}, ${y})`}>
        <line x1={0} y1={0} x2={0} y2={5} stroke="var(--rule-strong)" strokeWidth={1} />
        <text
          x={0}
          y={17}
          textAnchor="middle"
          fill="var(--ink-2)"
          fontFamily="var(--font-mono)"
          fontSize={10}
        >
          {t.label}
        </text>
      </g>
    ))}
    {axisLabel && (
      <text
        x={(xStart + xEnd) / 2}
        y={y + 32}
        textAnchor="middle"
        fill="var(--ink-3)"
        fontFamily="var(--font-mono)"
        fontSize={10}
      >
        {axisLabel}
      </text>
    )}
  </g>
);

export const TickAxisY: React.FC<{
  ticks: Array<{ pos: number; label: string }>;
  x: number;
  yStart: number;
  yEnd: number;
  axisLabel?: string;
}> = ({ ticks, x, yStart, yEnd, axisLabel }) => (
  <g aria-hidden="true">
    <line x1={x} y1={yStart} x2={x} y2={yEnd} stroke="var(--rule-strong)" strokeWidth={1} />
    {ticks.map((t, i) => (
      <g key={i} transform={`translate(${x}, ${t.pos})`}>
        <line x1={-5} y1={0} x2={0} y2={0} stroke="var(--rule-strong)" strokeWidth={1} />
        <text
          x={-8}
          y={3}
          textAnchor="end"
          fill="var(--ink-2)"
          fontFamily="var(--font-mono)"
          fontSize={10}
        >
          {t.label}
        </text>
      </g>
    ))}
    {axisLabel && (
      <text
        transform={`translate(${x - 38}, ${(yStart + yEnd) / 2}) rotate(-90)`}
        textAnchor="middle"
        fill="var(--ink-3)"
        fontFamily="var(--font-mono)"
        fontSize={10}
      >
        {axisLabel}
      </text>
    )}
  </g>
);

export const EstimateLegendStrip: React.FC<{ extra?: React.ReactNode }> = ({ extra }) => (
  <div className="flex flex-wrap items-center gap-3 font-mono-tech text-[11px] text-[var(--ink-2)]">
    <span className="inline-flex items-center gap-1.5">
      <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--ink-1)]" aria-hidden="true" />
      <span>Evaluated point (measured)</span>
    </span>
    <span className="inline-flex items-center gap-1.5">
      <span className="inline-block w-5 border-t border-dashed border-[var(--rule-strong)]" aria-hidden="true" />
      <EstimateBadge label="estimated contour" />
    </span>
    {extra}
  </div>
);

export const ChartWithTableToggle: React.FC<{
  ariaLabel: string;
  plot: React.ReactNode;
  table: React.ReactNode;
  defaultMode?: 'plot' | 'table';
}> = ({ ariaLabel, plot, table, defaultMode = 'plot' }) => {
  const [mode, setMode] = useState<'plot' | 'table'>(defaultMode);

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-end">
        <div className="inline-flex border border-[var(--rule-strong)] bg-[var(--bg-well)]" role="tablist" aria-label={`${ariaLabel} view mode`}>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'plot'}
            onClick={() => setMode('plot')}
            className={`inline-flex items-center gap-1 px-2.5 py-1 font-mono-tech text-[11px] cursor-pointer ${
              mode === 'plot' ? 'bg-[var(--ink-1)] text-[var(--bg-paper)] font-semibold' : 'text-[var(--ink-2)]'
            }`}
          >
            <ChartBar size={12} aria-hidden="true" />
            <span>Plot</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'table'}
            onClick={() => setMode('table')}
            className={`inline-flex items-center gap-1 border-l border-[var(--rule)] px-2.5 py-1 font-mono-tech text-[11px] cursor-pointer ${
              mode === 'table' ? 'bg-[var(--ink-1)] text-[var(--bg-paper)] font-semibold' : 'text-[var(--ink-2)]'
            }`}
          >
            <Table size={12} aria-hidden="true" />
            <span>Table</span>
          </button>
        </div>
      </div>
      {mode === 'plot' ? (
        <div role="img" aria-label={ariaLabel}>
          {plot}
        </div>
      ) : (
        <div className="overflow-x-auto">{table}</div>
      )}
    </div>
  );
};

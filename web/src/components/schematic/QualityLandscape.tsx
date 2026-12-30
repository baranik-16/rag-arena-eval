import React, { useMemo, useRef, useState } from 'react';
import { contours } from 'd3-contour';
import { geoPath } from 'd3-geo';
import { ChartWithTableToggle, EstimateLegendStrip, TickAxisX, TickAxisY } from './ChartKit';
import { EstimateBadge } from './SchematicPrimitives';

export interface LandscapePoint {
  id: string;
  label: string;
  x: number;
  y: number;
  z: number;
  ciLow?: number;
  ciHigh?: number;
  isPareto?: boolean;
  meta?: string;
}

export interface LandscapeSurface {
  interpolated: boolean;
  label: string;
  nx: number;
  ny: number;
  x_domain: [number, number];
  y_domain: [number, number];
  values: number[];
}

export interface QualityLandscapeProps {
  title: string;
  xLabel: string;
  yLabel: string;
  zLabel: string;
  surface: LandscapeSurface;
  points: LandscapePoint[];
  paretoRidge?: LandscapePoint[];
  onSelectPoint?: (pt: LandscapePoint) => void;
  formatX?: (v: number) => string;
  formatY?: (v: number) => string;
}

/**
 * F4 — Quality Landscape (d3-contour topographic plot).
 * Renders evaluated points as solid dots, IDW-interpolated contours as dashed lines
 * labelled "estimated", optional Pareto ridge line, and a draggable/keyboard coordinate probe
 * snapped to report the nearest evaluated configuration.
 */
export const QualityLandscape: React.FC<QualityLandscapeProps> = ({
  title,
  xLabel,
  yLabel,
  zLabel,
  surface,
  points,
  paretoRidge = [],
  onSelectPoint,
  formatX = (v) => v.toFixed(0),
  formatY = (v) => v.toFixed(2),
}) => {
  const W = 620;
  const H = 310;
  const pad = { top: 18, right: 24, bottom: 44, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const [xMin, xMax] = surface.x_domain;
  const [yMin, yMax] = surface.y_domain;

  const [probe, setProbe] = useState<{ x: number; y: number }>({
    x: (xMin + xMax) / 2,
    y: (yMin + yMax) / 2,
  });
  const draggingRef = useRef(false);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const sx = (xv: number) => pad.left + ((xv - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const sy = (yv: number) => pad.top + plotH - ((yv - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;

  // Compute d3-contour MultiPolygons scaled into plot SVG coordinates
  const contourPaths = useMemo(() => {
    const vals = surface.values;
    if (!vals.length) return [];
    const zMin = Math.min(...vals);
    const zMax = Math.max(...vals);
    const span = Math.max(1e-6, zMax - zMin);
    const thresholds = Array.from({ length: 7 }, (_, i) => zMin + (span * (i + 1)) / 8);

    const gen = contours().size([surface.nx, surface.ny]).thresholds(thresholds);
    const polys = gen(vals);
    const pathGen = geoPath();

    // Scale grid coords [0..nx, 0..ny] -> SVG plot rect
    const scaleX = plotW / Math.max(1, surface.nx - 1);
    const scaleY = plotH / Math.max(1, surface.ny - 1);

    return polys.map((poly, idx) => ({
      level: poly.value,
      idx,
      d: pathGen(poly) || '',
      transform: `translate(${pad.left}, ${pad.top + plotH}) scale(${scaleX}, ${-scaleY})`,
    }));
  }, [surface, plotW, plotH, pad.left, pad.top]);

  // Bilinear read from surface at probe coordinate (marked "estimated")
  const probeEstimate = useMemo(() => {
    const gx = Math.max(0, Math.min(surface.nx - 1, ((probe.x - xMin) / Math.max(1e-9, xMax - xMin)) * (surface.nx - 1)));
    const gy = Math.max(0, Math.min(surface.ny - 1, ((probe.y - yMin) / Math.max(1e-9, yMax - yMin)) * (surface.ny - 1)));
    const ix = Math.round(gx);
    const iy = Math.round(gy);
    return surface.values[iy * surface.nx + ix] ?? 0;
  }, [probe, surface, xMin, xMax, yMin, yMax]);

  // Nearest measured point to probe
  const nearest = useMemo(() => {
    if (!points.length) return null;
    const xSpan = Math.max(1e-9, xMax - xMin);
    const ySpan = Math.max(1e-9, yMax - yMin);
    let best = points[0];
    let bestD = Infinity;
    for (const p of points) {
      const d = Math.hypot((p.x - probe.x) / xSpan, (p.y - probe.y) / ySpan);
      if (d < bestD) {
        bestD = d;
        best = p;
      }
    }
    return best;
  }, [points, probe, xMin, xMax, yMin, yMax]);

  const updateProbeFromPointer = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    const py = ((clientY - rect.top) / rect.height) * H;
    const rx = Math.max(0, Math.min(1, (px - pad.left) / plotW));
    const ry = Math.max(0, Math.min(1, 1 - (py - pad.top) / plotH));
    setProbe({
      x: xMin + rx * (xMax - xMin),
      y: yMin + ry * (yMax - yMin),
    });
  };

  const xTicks = Array.from({ length: 5 }, (_, i) => {
    const v = xMin + ((xMax - xMin) * i) / 4;
    return { pos: sx(v), label: formatX(v) };
  });
  const yTicks = Array.from({ length: 5 }, (_, i) => {
    const v = yMin + ((yMax - yMin) * i) / 4;
    return { pos: sy(v), label: formatY(v) };
  });

  const ridgePath = useMemo(() => {
    if (paretoRidge.length < 2) return '';
    return paretoRidge
      .map((p, i) => {
        const px = pad.left + ((p.x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
        const py = pad.top + plotH - ((p.y - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;
        return `${i === 0 ? 'M' : 'L'} ${px} ${py}`;
      })
      .join(' ');
  }, [paretoRidge, xMin, xMax, yMin, yMax, pad.left, pad.top, plotW, plotH]);

  const plot = (
    <div className="space-y-3">
      <EstimateLegendStrip
        extra={
          paretoRidge.length >= 2 ? (
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block w-5 border-t-2 border-[var(--signal-found)]" aria-hidden="true" />
              <span>Pareto ridge</span>
            </span>
          ) : null
        }
      />

      <div className="w-full overflow-x-auto border border-[var(--rule)] bg-[var(--bg-paper)]">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto min-w-[460px] w-full select-none cursor-crosshair"
          onPointerDown={(e) => {
            draggingRef.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            updateProbeFromPointer(e.clientX, e.clientY);
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) return;
            updateProbeFromPointer(e.clientX, e.clientY);
          }}
          onPointerUp={() => {
            draggingRef.current = false;
          }}
        >
          {/* Dashed estimated d3-contour isolines */}
          {contourPaths.map((c) => (
            <path
              key={c.idx}
              d={c.d}
              transform={c.transform}
              fill="var(--pen-dense)"
              fillOpacity={0.03 + c.idx * 0.015}
              stroke="var(--pen-dense)"
              strokeWidth={0.9}
              strokeDasharray="3 3"
              vectorEffect="non-scaling-stroke"
            />
          ))}

          {/* Optional Pareto ridge line */}
          {ridgePath && (
            <path
              d={ridgePath}
              fill="none"
              stroke="var(--signal-found)"
              strokeWidth={2}
            />
          )}

          {/* Leader line from probe to nearest measured configuration */}
          {nearest && (
            <line
              x1={sx(probe.x)}
              y1={sy(probe.y)}
              x2={sx(nearest.x)}
              y2={sy(nearest.y)}
              stroke="var(--ink-2)"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
          )}

          {/* Measured evaluated points */}
          {points.map((pt) => {
            const isNear = nearest?.id === pt.id;
            return (
              <g
                key={pt.id}
                className="cursor-pointer"
                onClick={(e) => {
                  e.stopPropagation();
                  setProbe({ x: pt.x, y: pt.y });
                  onSelectPoint?.(pt);
                }}
              >
                <circle
                  cx={sx(pt.x)}
                  cy={sy(pt.y)}
                  r={isNear ? 5.5 : pt.isPareto ? 4.5 : 3.5}
                  fill={pt.isPareto ? 'var(--signal-found)' : 'var(--ink-1)'}
                  stroke="var(--bg-paper)"
                  strokeWidth={1.2}
                />
              </g>
            );
          })}

          {/* Draggable / keyboard-accessible coordinate probe */}
          <g
            tabIndex={0}
            role="slider"
            aria-label={`${title} probe. X ${formatX(probe.x)}, Y ${formatY(probe.y)}, estimated ${zLabel} ${probeEstimate.toFixed(4)}`}
            aria-valuenow={Number(probeEstimate.toFixed(4))}
            onKeyDown={(e) => {
              const dx = (xMax - xMin) * (e.shiftKey ? 0.1 : 0.04);
              const dy = (yMax - yMin) * (e.shiftKey ? 0.1 : 0.04);
              if (e.key === 'ArrowRight') {
                e.preventDefault();
                setProbe((p) => ({ ...p, x: Math.min(xMax, p.x + dx) }));
              } else if (e.key === 'ArrowLeft') {
                e.preventDefault();
                setProbe((p) => ({ ...p, x: Math.max(xMin, p.x - dx) }));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setProbe((p) => ({ ...p, y: Math.min(yMax, p.y + dy) }));
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setProbe((p) => ({ ...p, y: Math.max(yMin, p.y - dy) }));
              }
            }}
          >
            <line
              x1={sx(probe.x) - 8}
              y1={sy(probe.y)}
              x2={sx(probe.x) + 8}
              y2={sy(probe.y)}
              stroke="var(--signal-lost)"
              strokeWidth={1.4}
            />
            <line
              x1={sx(probe.x)}
              y1={sy(probe.y) - 8}
              x2={sx(probe.x)}
              y2={sy(probe.y) + 8}
              stroke="var(--signal-lost)"
              strokeWidth={1.4}
            />
            <circle cx={sx(probe.x)} cy={sy(probe.y)} r={5} fill="none" stroke="var(--signal-lost)" strokeWidth={1.4} />
          </g>

          <TickAxisX ticks={xTicks} y={pad.top + plotH} xStart={pad.left} xEnd={pad.left + plotW} axisLabel={xLabel} />
          <TickAxisY ticks={yTicks} x={pad.left} yStart={pad.top} yEnd={pad.top + plotH} axisLabel={yLabel} />
        </svg>
      </div>

      {/* Probe readout strip: estimated surface vs nearest measured point */}
      <div className="grid gap-2 sm:grid-cols-2 font-mono-tech text-xs">
        <div className="border border-dashed border-[var(--rule-strong)] bg-[var(--bg-well)] p-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] uppercase text-[var(--ink-3)]">Probe Coordinate</span>
            <EstimateBadge label="estimated" />
          </div>
          <div className="mt-1 text-[var(--ink-1)]">
            {xLabel}: <strong>{formatX(probe.x)}</strong> · {yLabel}: <strong>{formatY(probe.y)}</strong>
          </div>
          <div className="mt-0.5 text-[var(--ink-2)]">
            Interpolated {zLabel}: <strong>{probeEstimate.toFixed(4)}</strong>
          </div>
        </div>

        {nearest && (
          <div className="border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] uppercase text-[var(--ink-3)]">Nearest Evaluated Point</span>
              <span className="border border-[var(--signal-found)] px-1 text-[10px] text-[var(--signal-found)]">
                MEASURED
              </span>
            </div>
            <div className="mt-1 font-semibold text-[var(--ink-1)]">{nearest.label}</div>
            <div className="mt-0.5 text-[var(--ink-2)]">
              {zLabel}: <strong>{nearest.z.toFixed(4)}</strong>
              {nearest.ciLow != null && nearest.ciHigh != null
                ? ` · 95% CI [${nearest.ciLow.toFixed(3)}, ${nearest.ciHigh.toFixed(3)}]`
                : ''}
              {nearest.meta ? ` · ${nearest.meta}` : ''}
            </div>
          </div>
        )}
      </div>
    </div>
  );

  const table = (
    <table className="w-full border-collapse text-left font-mono-tech text-xs">
      <thead>
        <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
          <th className="py-1.5 pr-3">Configuration</th>
          <th className="py-1.5 pr-3">{xLabel}</th>
          <th className="py-1.5 pr-3">{yLabel}</th>
          <th className="py-1.5 pr-3">{zLabel} (Measured)</th>
          <th className="py-1.5">Pareto</th>
        </tr>
      </thead>
      <tbody>
        {points.map((pt) => (
          <tr key={pt.id} className="border-b border-[var(--rule)]">
            <td className="py-1.5 pr-3 font-medium">{pt.label}</td>
            <td className="py-1.5 pr-3">{formatX(pt.x)}</td>
            <td className="py-1.5 pr-3">{formatY(pt.y)}</td>
            <td className="py-1.5 pr-3 font-semibold">{pt.z.toFixed(4)}</td>
            <td className="py-1.5">{pt.isPareto ? 'YES' : '—'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );

  return (
    <ChartWithTableToggle
      ariaLabel={`${title}: ${points.length} evaluated points with dashed estimated contours`}
      plot={plot}
      table={table}
    />
  );
};

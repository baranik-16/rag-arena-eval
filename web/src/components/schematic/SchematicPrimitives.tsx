import React from 'react';
import { Check, WarningCircle, X } from '@phosphor-icons/react';
import type { StrategyFamily } from '../../lib/api';
import {
  STRATEGY_META,
  computeUncertaintyAxes,
  type MarkerShape,
  trustPenColor,
} from '../../lib/strategyMeta';

/* ==========================================================================
   1. GEOMETRIC MARKER SVG (redundant non-colour channel for every family)
   ========================================================================== */
export const MarkerGlyph: React.FC<{ shape: MarkerShape; color: string; size?: number }> = ({
  shape,
  color,
  size = 10,
}) => {
  const half = size / 2;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true" className="shrink-0">
      {shape === 'circle' && <circle cx={half} cy={half} r={half - 1} fill={color} />}
      {shape === 'square' && <rect x={1} y={1} width={size - 2} height={size - 2} fill={color} />}
      {shape === 'diamond' && (
        <polygon points={`${half},0.8 ${size - 0.8},${half} ${half},${size - 0.8} 0.8,${half}`} fill={color} />
      )}
      {shape === 'triangle' && (
        <polygon points={`${half},1 ${size - 1},${size - 1} 1,${size - 1}`} fill={color} />
      )}
      {shape === 'cross' && (
        <path
          d={`M2 2L${size - 2} ${size - 2}M${size - 2} 2L2 ${size - 2}`}
          stroke={color}
          strokeWidth={1.8}
          strokeLinecap="square"
        />
      )}
      {shape === 'hexagon' && (
        <polygon
          points={`${half},0.8 ${size - 1},${size * 0.3} ${size - 1},${size * 0.7} ${half},${size - 0.8} 1,${size * 0.7} 1,${size * 0.3}`}
          fill={color}
        />
      )}
    </svg>
  );
};

/* ==========================================================================
   2. STRATEGY GLYPH (pen colour + geometric marker + Phosphor icon)
   ========================================================================== */
export const StrategyGlyph: React.FC<{ family: StrategyFamily; label?: string; className?: string }> = ({
  family,
  label,
  className = '',
}) => {
  const spec = STRATEGY_META[family] || STRATEGY_META.hybrid;
  const IconComp = spec.icon;
  return (
    <span
      className={`inline-flex items-center gap-1.5 border border-[var(--rule)] bg-[var(--bg-well)] px-2 py-0.5 font-mono-tech text-[11px] font-medium text-[var(--ink-1)] ${className}`}
      style={{ borderLeftWidth: '3px', borderLeftColor: spec.penVar }}
    >
      <MarkerGlyph shape={spec.marker} color={spec.penVar} size={9} />
      <IconComp size={13} weight="regular" style={{ color: spec.penVar }} aria-hidden="true" />
      <span>{label ?? spec.label}</span>
    </span>
  );
};

/* ==========================================================================
   3. EVIDENCE FOUND vs MISSED TAG & ESTIMATE BADGE
   ========================================================================== */
export const EvidenceTag: React.FC<{ found: boolean; label?: string; className?: string }> = ({
  found,
  label,
  className = '',
}) => (
  <span
    className={`inline-flex items-center gap-1.5 border px-2 py-0.5 font-mono-tech text-[11px] font-medium ${
      found ? '' : 'hatch-lost'
    } ${className}`}
    style={{
      borderColor: found ? 'var(--signal-found)' : 'var(--signal-lost)',
      backgroundColor: found ? 'var(--signal-found-tint)' : undefined,
      color: found ? 'var(--signal-found)' : 'var(--signal-lost)',
    }}
  >
    {found ? <Check size={12} weight="bold" aria-hidden="true" /> : <X size={12} weight="bold" aria-hidden="true" />}
    <span>{label ?? (found ? 'Evidence found' : 'Evidence missed')}</span>
  </span>
);

export const EstimateBadge: React.FC<{ label?: string; className?: string }> = ({
  label = 'estimated',
  className = '',
}) => (
  <span
    className={`inline-flex items-center gap-1 border border-dashed border-[var(--rule-strong)] bg-[var(--bg-well)] px-1.5 py-0.5 font-mono-tech text-[10px] uppercase tracking-wider text-[var(--ink-2)] ${className}`}
  >
    {label}
  </span>
);

export const TrustReadout: React.FC<{ score: number; label?: string }> = ({ score, label }) => {
  const pen = trustPenColor(score);
  return (
    <span
      className="inline-flex items-center gap-1.5 border border-[var(--rule)] bg-[var(--bg-panel)] px-2 py-0.5 font-mono-tech text-[11px] tabular-nums"
      style={{ color: pen, borderColor: pen }}
    >
      <span className="inline-block h-2 w-2" style={{ backgroundColor: pen }} aria-hidden="true" />
      <span>{label ?? `${(score * 100).toFixed(1)}%`}</span>
    </span>
  );
};

/* ==========================================================================
   4. F7 — UNCERTAINTY TYPOGRAPHY (Variable Roboto Flex wght + wdth axes)
   Narrow 95% CI -> tighter, heavier digits (high precision)
   Wide 95% CI   -> lighter, wider digits (lower precision) + inline CI bar
   ========================================================================== */
export interface MetricValueProps {
  value: number | null | undefined;
  ciLow?: number | null;
  ciHigh?: number | null;
  format?: (v: number) => string;
  showBar?: boolean;
  className?: string;
}

export const MetricValue: React.FC<MetricValueProps> = ({
  value,
  ciLow,
  ciHigh,
  format = (v) => v.toFixed(4),
  showBar = true,
  className = '',
}) => {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return <span className="font-mono-tech text-[var(--ink-3)]">—</span>;
  }
  const hasCi = ciLow !== null && ciLow !== undefined && ciHigh !== null && ciHigh !== undefined;
  const ciWidth = hasCi ? Math.max(0, ciHigh - ciLow) : null;
  const { wght, wdth, precisionLabel } = computeUncertaintyAxes(ciWidth);

  const ariaLabel = hasCi
    ? `${format(value)}, 95 percent confidence interval ${format(ciLow)} to ${format(ciHigh)}, ${precisionLabel}`
    : format(value);

  // Whisker relative width capped to 100% of a 48px track (0.10 CI width = full track)
  const whiskerPct = ciWidth !== null ? Math.max(10, Math.min(100, (ciWidth / 0.1) * 100)) : 0;

  return (
    <span
      className={`inline-flex flex-col items-start leading-none ${className}`}
      aria-label={ariaLabel}
      title={hasCi ? `95% CI [${format(ciLow)}, ${format(ciHigh)}] (width ${ciWidth?.toFixed(4)}, ${precisionLabel})` : format(value)}
    >
      <span
        className="font-metric-var text-[15px] text-[var(--ink-1)]"
        style={{ fontVariationSettings: `"wght" ${wght}, "wdth" ${wdth}` }}
      >
        {format(value)}
      </span>
      {showBar && hasCi && (
        <span className="mt-1 flex items-center gap-1.5" aria-hidden="true">
          <span className="relative inline-block h-[4px] w-12 bg-[var(--bg-well)] border border-[var(--rule)]">
            <span
              className="absolute top-0 bottom-0 left-1/2 -translate-x-1/2 bg-[var(--ink-2)]"
              style={{ width: `${whiskerPct}%` }}
            />
          </span>
          <span className="font-mono-tech text-[10px] text-[var(--ink-3)]">
            ±{((ciWidth ?? 0) / 2).toFixed(3)}
          </span>
        </span>
      )}
    </span>
  );
};

export const UncertaintyLegend: React.FC<{ className?: string }> = ({ className = '' }) => (
  <div
    className={`flex flex-wrap items-center gap-x-4 gap-y-1 border border-[var(--rule)] bg-[var(--bg-well)] px-3 py-2 text-[11px] text-[var(--ink-2)] ${className}`}
  >
    <span className="font-mono-tech uppercase tracking-wider text-[10px] text-[var(--ink-3)]">
      Uncertainty Type:
    </span>
    <span className="inline-flex items-center gap-1.5">
      <span className="font-metric-var text-sm text-[var(--ink-1)]" style={{ fontVariationSettings: '"wght" 760, "wdth" 84' }}>
        0.5293
      </span>
      <span>narrow 95% CI</span>
    </span>
    <span className="inline-flex items-center gap-1.5">
      <span className="font-metric-var text-sm text-[var(--ink-1)]" style={{ fontVariationSettings: '"wght" 360, "wdth" 116' }}>
        0.3486
      </span>
      <span>wide 95% CI (whisker shows span)</span>
    </span>
  </div>
);

/* ==========================================================================
   5. EDITORIAL LAYOUT PRIMITIVES: Rule, Sidenote, FigureFrame
   ========================================================================== */
export const Rule: React.FC<{ label?: string; className?: string }> = ({ label, className = '' }) => (
  <div className={`flex items-center gap-3 ${className}`} role="separator">
    {label && (
      <span className="shrink-0 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-[var(--ink-3)]">
        {label}
      </span>
    )}
    <div className="h-px flex-1 bg-[var(--rule)]" />
  </div>
);

export const Sidenote: React.FC<{ index?: string | number; title?: string; children: React.ReactNode }> = ({
  index,
  title,
  children,
}) => (
  <aside className="border-l-2 border-[var(--rule-strong)] pl-3 text-xs leading-relaxed text-[var(--ink-2)]">
    <div className="flex items-center gap-1.5 font-mono-tech text-[10px] uppercase tracking-wider text-[var(--ink-3)]">
      {index !== undefined && <span>[{index}]</span>}
      {title && <span>{title}</span>}
    </div>
    <div className="mt-1">{children}</div>
  </aside>
);

export interface FigureFrameProps {
  figNumber: string;
  title: string;
  caption?: string;
  sidenote?: React.ReactNode;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

/** Technical figure wrapper with registration crosshairs, Fig. N tag, hairline rules, and left margin caption/sidenote. */
export const FigureFrame: React.FC<FigureFrameProps> = ({
  figNumber,
  title,
  caption,
  sidenote,
  actions,
  children,
  className = '',
}) => (
  <figure className={`relative border-t border-b border-[var(--rule-strong)] bg-[var(--bg-panel)] ${className}`}>
    {/* Subtle corner registration marks */}
    <span aria-hidden="true" className="pointer-events-none absolute -top-[7px] -left-[4px] font-mono-tech text-[10px] text-[var(--ink-3)]">
      +
    </span>
    <span aria-hidden="true" className="pointer-events-none absolute -top-[7px] -right-[4px] font-mono-tech text-[10px] text-[var(--ink-3)]">
      +
    </span>

    <div className="grid grid-cols-1 lg:grid-cols-12">
      {/* Left technical margin: Figure number, title, caption, sidenote */}
      <div className="flex flex-col justify-between gap-3 border-b border-[var(--rule)] p-4 lg:col-span-3 lg:border-r lg:border-b-0">
        <div className="space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-3)]">
              {figNumber}
            </span>
          </div>
          <h2 className="font-display text-base font-semibold leading-snug text-[var(--ink-1)]">{title}</h2>
          {caption && (
            <figcaption className="text-xs leading-relaxed text-[var(--ink-2)]">{caption}</figcaption>
          )}
        </div>
        {sidenote && <div className="pt-2">{sidenote}</div>}
      </div>

      {/* Main plot / data content column */}
      <div className="min-w-0 p-4 lg:col-span-9">
        {actions && (
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rule)] pb-2.5">
            {actions}
          </div>
        )}
        {children}
      </div>
    </div>
  </figure>
);

/* ==========================================================================
   6. SCHEMATIC CONTROLS: Button, SegmentedControl, Input, Skeleton, EmptyPanel
   ========================================================================== */
export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  size?: 'sm' | 'md';
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ variant = 'secondary', size = 'md', className = '', children, ...rest }, ref) => {
    const base =
      'inline-flex items-center justify-center gap-1.5 font-mono-tech font-medium border transition-colors duration-100 disabled:opacity-45 disabled:pointer-events-none cursor-pointer select-none';
    const sizing = size === 'sm' ? 'min-h-[34px] px-2.5 text-xs' : 'min-h-[40px] px-3.5 text-xs';
    const styles = {
      primary:
        'bg-[var(--ink-1)] text-[var(--bg-paper)] border-[var(--ink-1)] hover:opacity-90',
      secondary:
        'bg-[var(--bg-panel)] text-[var(--ink-1)] border-[var(--rule-strong)] hover:bg-[var(--bg-hover)]',
      ghost:
        'bg-transparent text-[var(--ink-2)] border-transparent hover:border-[var(--rule)] hover:bg-[var(--bg-well)] hover:text-[var(--ink-1)]',
      danger:
        'bg-[var(--signal-lost-tint)] text-[var(--signal-lost)] border-[var(--signal-lost)] hover:opacity-90',
    }[variant];

    return (
      <button ref={ref} className={`${base} ${sizing} ${styles} ${className}`} {...rest}>
        {children}
      </button>
    );
  },
);
Button.displayName = 'Button';

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  badge?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
  className = '',
}: {
  options: SegmentOption<T>[];
  value: T;
  onChange: (next: T) => void;
  ariaLabel: string;
  className?: string;
}) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`inline-flex flex-wrap border border-[var(--rule-strong)] bg-[var(--bg-well)] ${className}`}
    >
      {options.map((opt, idx) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            role="tab"
            aria-selected={active}
            type="button"
            onClick={() => onChange(opt.value)}
            className={`min-h-[34px] px-3 py-1 font-mono-tech text-xs transition-colors duration-100 cursor-pointer ${
              idx > 0 ? 'border-l border-[var(--rule)]' : ''
            } ${
              active
                ? 'bg-[var(--ink-1)] text-[var(--bg-paper)] font-semibold'
                : 'text-[var(--ink-2)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-1)]'
            }`}
          >
            <span>{opt.label}</span>
            {opt.badge && <span className="ml-1.5 opacity-75">[{opt.badge}]</span>}
          </button>
        );
      })}
    </div>
  );
}

export const Input: React.FC<React.InputHTMLAttributes<HTMLInputElement>> = ({ className = '', ...rest }) => (
  <input
    className={`min-h-[38px] w-full border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-3 font-mono-tech text-xs text-[var(--ink-1)] placeholder:text-[var(--ink-3)] ${className}`}
    {...rest}
  />
);

export const Skeleton: React.FC<{ className?: string }> = ({ className = 'h-5 w-full' }) => (
  <div className={`border border-[var(--rule)] bg-[var(--bg-well)] ${className}`} aria-hidden="true" />
);

export const EmptyPanel: React.FC<{
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
}> = ({ title, description, actionLabel, onAction }) => (
  <div className="border border-[var(--rule-strong)] bg-[var(--bg-panel)] p-8 text-center">
    <WarningCircle size={24} className="mx-auto text-[var(--ink-3)]" aria-hidden="true" />
    <h3 className="mt-2 font-display text-base font-semibold text-[var(--ink-1)]">{title}</h3>
    <p className="mx-auto mt-1 max-w-md text-xs text-[var(--ink-2)]">{description}</p>
    {actionLabel && onAction && (
      <Button variant="primary" className="mt-4" onClick={onAction}>
        {actionLabel}
      </Button>
    )}
  </div>
);

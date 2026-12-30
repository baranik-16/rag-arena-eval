import React from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { CheckCircle2, X, XCircle, type LucideIcon } from 'lucide-react';
import type { StrategyFamily } from '../../lib/api';
import { STRATEGY_META, trustColor } from '../../lib/strategyMeta';
import { useArenaStore } from '../../store/useArenaStore';
import { Icon, type IconSize } from './Icon';

export const StrategyChip: React.FC<{ family: StrategyFamily; label?: string; className?: string }> = ({
  family,
  label,
  className = '',
}) => {
  const m = STRATEGY_META[family] || STRATEGY_META.hybrid;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium alpha-border-subtle ${className}`}
      style={{
        backgroundColor: m.softVar,
        color: m.inkVar,
        borderColor: `color-mix(in oklch, ${m.colorVar} 30%, transparent)`,
      }}
    >
      <Icon icon={m.icon} size={16} />
      <span>{label ?? m.label}</span>
    </span>
  );
};

/* -------------------- Evidence Found vs Missed Badge -------------------- */
export const EvidenceBadge: React.FC<{ found: boolean; label?: string; className?: string }> = ({
  found,
  label,
  className = '',
}) => (
  <span
    className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs font-medium ${
      found ? '' : 'evidence-missed-hatch'
    } ${className}`}
    style={{
      backgroundColor: found ? 'var(--ev-found-bg)' : undefined,
      color: found ? 'var(--ev-found)' : 'var(--ev-missed)',
      border: `1px solid ${found ? 'var(--ev-found-border)' : 'var(--ev-missed-border)'}`,
    }}
  >
    <Icon icon={found ? CheckCircle2 : XCircle} size={16} />
    <span>{label ?? (found ? 'Evidence found' : 'Evidence missed')}</span>
  </span>
);

/* -------------------- Trust Heat Pill (OKLCH) -------------------- */
export const TrustBadge: React.FC<{ score: number; label?: string }> = ({ score, label }) => {
  const c = trustColor(score);
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium tabular-nums"
      style={{
        color: c,
        backgroundColor: `color-mix(in oklch, ${c} 14%, transparent)`,
        border: `1px solid color-mix(in oklch, ${c} 32%, transparent)`,
      }}
    >
      <span className="h-2 w-2 rounded-full" style={{ backgroundColor: c }} />
      <span>{label ?? `${(score * 100).toFixed(1)}% trust`}</span>
    </span>
  );
};

/* -------------------- Button & IconButton (Fitts >= 44px touch) -------------------- */
export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  size?: 'sm' | 'md';
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ variant = 'secondary', size = 'md', className = '', children, ...rest }, ref) => {
    const base =
      'inline-flex items-center justify-center gap-2 rounded-xl font-medium transition-transform active:scale-[0.97] disabled:opacity-50 disabled:pointer-events-none cursor-pointer select-none';
    const sizing = size === 'sm' ? 'min-h-[36px] px-3 text-xs' : 'min-h-[44px] px-4 text-sm';
    const styles = {
      primary:
        'bg-[var(--accent)] text-[var(--accent-ink)] shadow-[var(--shadow-sm)] hover:brightness-105',
      secondary:
        'bg-[var(--bg-surface)] text-[var(--ink-1)] alpha-border shadow-[var(--shadow-sm)] hover:bg-[var(--bg-surface-2)]',
      ghost: 'bg-transparent text-[var(--ink-2)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--ink-1)]',
      danger:
        'bg-[var(--ev-missed-bg)] text-[var(--ev-missed)] border border-[var(--ev-missed-border)] hover:brightness-105',
    }[variant];

    return (
      <button ref={ref} className={`${base} ${sizing} ${styles} ${className}`} {...rest}>
        {children}
      </button>
    );
  },
);
Button.displayName = 'Button';

export interface IconButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  icon?: LucideIcon;
  iconSize?: IconSize;
  label: string;
}

export const IconButton = React.forwardRef<HTMLButtonElement, IconButtonProps>(
  ({ icon, iconSize = 20, label, className = '', children, ...rest }, ref) => (
    <button
      ref={ref}
      aria-label={label}
      title={label}
      className={`inline-flex h-11 w-11 items-center justify-center rounded-xl bg-[var(--bg-surface)] text-[var(--ink-2)] alpha-border shadow-[var(--shadow-sm)] transition-transform hover:bg-[var(--bg-surface-2)] hover:text-[var(--ink-1)] active:scale-[0.95] cursor-pointer ${className}`}
      {...rest}
    >
      {children ?? (icon ? <Icon icon={icon} size={iconSize} /> : null)}
    </button>
  ),
);
IconButton.displayName = 'IconButton';

/* -------------------- Pill Group (Shared-layout sliding indicator) -------------------- */
export interface PillOption<T extends string> {
  value: T;
  label: string;
  badge?: string;
}

export function PillGroup<T extends string>({
  options,
  value,
  onChange,
  layoutId,
  ariaLabel,
  className = '',
}: {
  options: PillOption<T>[];
  value: T;
  onChange: (next: T) => void;
  layoutId: string;
  ariaLabel: string;
  className?: string;
}) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`inline-flex flex-wrap items-center gap-1 rounded-2xl bg-[var(--bg-surface-2)] p-1 alpha-border-subtle ${className}`}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            role="tab"
            aria-selected={active}
            type="button"
            onClick={() => onChange(opt.value)}
            className={`relative min-h-[38px] rounded-xl px-3.5 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
              active ? 'text-[var(--ink-1)]' : 'text-[var(--ink-3)] hover:text-[var(--ink-2)]'
            }`}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                className="absolute inset-0 rounded-xl bg-[var(--bg-elevated)] alpha-border shadow-[var(--shadow-sm)]"
              />
            )}
            <span className="relative z-10 inline-flex items-center gap-1.5">
              <span>{opt.label}</span>
              {opt.badge && (
                <span className="rounded-md bg-[var(--bg-surface-2)] px-1.5 py-0.5 text-[10px] tabular-nums text-[var(--ink-3)]">
                  {opt.badge}
                </span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/* -------------------- Layered Card -------------------- */
export const Card: React.FC<
  React.HTMLAttributes<HTMLDivElement> & { interactive?: boolean; padding?: 'none' | 'sm' | 'md' }
> = ({ interactive = false, padding = 'md', className = '', children, ...rest }) => {
  const pad = padding === 'none' ? '' : padding === 'sm' ? 'p-4' : 'p-5';
  const hover = interactive
    ? 'transition-transform duration-200 hover:-translate-y-0.5 hover:shadow-[var(--shadow-md)]'
    : '';
  return (
    <div
      className={`rounded-2xl bg-[var(--bg-surface)] alpha-border shadow-[var(--shadow-sm)] ${pad} ${hover} ${className}`}
      {...rest}
    >
      {children}
    </div>
  );
};

/* -------------------- Input -------------------- */
export const Input: React.FC<React.InputHTMLAttributes<HTMLInputElement>> = ({ className = '', ...rest }) => (
  <input
    className={`min-h-[44px] w-full rounded-xl bg-[var(--bg-surface)] px-3.5 text-sm text-[var(--ink-1)] placeholder:text-[var(--ink-3)] alpha-border shadow-[var(--shadow-sm)] focus:border-[var(--accent)] ${className}`}
    {...rest}
  />
);

/* -------------------- Skeleton -------------------- */
export const Skeleton: React.FC<{ className?: string }> = ({ className = 'h-5 w-full' }) => (
  <div className={`animate-pulse rounded-lg bg-[var(--bg-surface-3)] ${className}`} />
);

/* -------------------- Empty / Error State (Warm copy + inline SVG) -------------------- */
export const EmptyState: React.FC<{
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
}> = ({ title, description, actionLabel, onAction }) => (
  <Card className="flex flex-col items-center justify-center py-12 text-center">
    <svg
      width="72"
      height="72"
      viewBox="0 0 72 72"
      fill="none"
      aria-hidden="true"
      className="mb-4 text-[var(--ink-3)]"
    >
      <circle cx="36" cy="36" r="28" stroke="currentColor" strokeOpacity="0.22" strokeWidth="1.75" strokeDasharray="4 4" />
      <rect x="23" y="24" width="26" height="24" rx="5" stroke="currentColor" strokeOpacity="0.55" strokeWidth="1.75" />
      <path d="M29 33h14M29 39h9" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
    </svg>
    <h3 className="text-base font-semibold text-[var(--ink-1)]">{title}</h3>
    <p className="mt-1.5 max-w-md text-sm text-[var(--ink-2)]">{description}</p>
    {actionLabel && onAction && (
      <Button variant="primary" className="mt-5" onClick={onAction}>
        {actionLabel}
      </Button>
    )}
  </Card>
);

/* -------------------- Toast Viewport -------------------- */
export const ToastViewport: React.FC = () => {
  const toasts = useArenaStore((s) => s.toasts);
  const dismissToast = useArenaStore((s) => s.dismissToast);
  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed right-4 bottom-20 z-50 flex flex-col gap-2 md:bottom-5"
    >
      <AnimatePresence>
        {toasts.map((t) => (
          <motion.div
            key={t.id}
            initial={{ opacity: 0, y: 14, scale: 0.94 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.95 }}
            transition={{ duration: 0.2 }}
            className="pointer-events-auto flex items-center gap-2.5 rounded-xl bg-[var(--bg-elevated)] px-3.5 py-2.5 text-sm text-[var(--ink-1)] alpha-border-strong shadow-[var(--shadow-md)]"
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{
                backgroundColor:
                  t.tone === 'success'
                    ? 'var(--ev-found)'
                    : t.tone === 'warning'
                      ? 'var(--strat-lexical)'
                      : 'var(--accent)',
              }}
            />
            <span>{t.message}</span>
            <button
              type="button"
              onClick={() => dismissToast(t.id)}
              aria-label="Dismiss notification"
              className="ml-1 rounded-md p-1 text-[var(--ink-3)] hover:text-[var(--ink-1)] cursor-pointer"
            >
              <Icon icon={X} size={16} />
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
};

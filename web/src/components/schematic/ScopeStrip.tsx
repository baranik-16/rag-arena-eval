import React from 'react';
import { Funnel, X } from '@phosphor-icons/react';
import {
  countActiveFilters,
  queriesInScope,
  TOTAL_TEST_QUERIES,
  useCrossfilterStore,
} from '../../store/useCrossfilterStore';

/** F13 — Global Crossfilter Scope Strip: shows active brushed/selected filters and query count in scope. */
export const ScopeStrip: React.FC = () => {
  const datasets = useCrossfilterStore((s) => s.datasets);
  const families = useCrossfilterStore((s) => s.families);
  const latencyRange = useCrossfilterStore((s) => s.latencyRange);
  const ndcgRange = useCrossfilterStore((s) => s.ndcgRange);
  const failureCategory = useCrossfilterStore((s) => s.failureCategory);
  const toggleDataset = useCrossfilterStore((s) => s.toggleDataset);
  const toggleFamily = useCrossfilterStore((s) => s.toggleFamily);
  const setLatencyRange = useCrossfilterStore((s) => s.setLatencyRange);
  const setNdcgRange = useCrossfilterStore((s) => s.setNdcgRange);
  const setFailureCategory = useCrossfilterStore((s) => s.setFailureCategory);
  const clearAll = useCrossfilterStore((s) => s.clearAll);

  const activeCount = countActiveFilters({ datasets, families, latencyRange, ndcgRange, failureCategory });
  if (activeCount === 0) return null;

  const qCount = queriesInScope(datasets);

  return (
    <div
      role="region"
      aria-label="Active crossfilter scope"
      data-testid="scope-strip"
      className="border-t border-[var(--rule)] bg-[var(--bg-well)]"
    >
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-3 py-1.5 font-mono-tech text-[11px] md:px-5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 font-semibold uppercase text-[var(--ink-2)]">
            <Funnel size={13} aria-hidden="true" />
            <span>Scope:</span>
          </span>

          {datasets.map((ds) => (
            <button
              key={`ds-${ds}`}
              type="button"
              onClick={() => toggleDataset(ds)}
              className="inline-flex items-center gap-1 border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-[var(--ink-1)] hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              <span>dataset:{ds}</span>
              <X size={11} aria-hidden="true" />
            </button>
          ))}

          {families.map((fam) => (
            <button
              key={`fam-${fam}`}
              type="button"
              onClick={() => toggleFamily(fam)}
              className="inline-flex items-center gap-1 border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-[var(--ink-1)] hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              <span>family:{fam}</span>
              <X size={11} aria-hidden="true" />
            </button>
          ))}

          {latencyRange && (
            <button
              type="button"
              onClick={() => setLatencyRange(null)}
              className="inline-flex items-center gap-1 border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-[var(--ink-1)] hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              <span>
                latency:{latencyRange[0].toFixed(0)}–{latencyRange[1].toFixed(0)}ms
              </span>
              <X size={11} aria-hidden="true" />
            </button>
          )}

          {ndcgRange && (
            <button
              type="button"
              onClick={() => setNdcgRange(null)}
              className="inline-flex items-center gap-1 border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-[var(--ink-1)] hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              <span>
                nDCG:{ndcgRange[0].toFixed(2)}–{ndcgRange[1].toFixed(2)}
              </span>
              <X size={11} aria-hidden="true" />
            </button>
          )}

          {failureCategory && (
            <button
              type="button"
              onClick={() => setFailureCategory(null)}
              className="inline-flex items-center gap-1 border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-[var(--ink-1)] hover:bg-[var(--bg-hover)] cursor-pointer"
            >
              <span>failure:{failureCategory}</span>
              <X size={11} aria-hidden="true" />
            </button>
          )}
        </div>

        <div className="flex items-center gap-3">
          <span className="text-[var(--ink-2)] tabular-nums">
            <strong>{qCount.toLocaleString()}</strong> / {TOTAL_TEST_QUERIES.toLocaleString()} queries in scope
          </span>
          <button
            type="button"
            onClick={clearAll}
            className="border border-[var(--rule-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-[10px] uppercase text-[var(--ink-1)] hover:bg-[var(--bg-hover)] cursor-pointer"
          >
            Clear all
          </button>
        </div>
      </div>
    </div>
  );
};

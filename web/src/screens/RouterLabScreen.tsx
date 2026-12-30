import React, { useMemo, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { api, type StrategyFamily } from '../lib/api';
import { STRATEGY_META } from '../lib/strategyMeta';
import { useCrossfilterStore } from '../store/useCrossfilterStore';
import { ChartWithTableToggle, TickAxisX, TickAxisY } from '../components/schematic/ChartKit';
import {
  Button,
  FigureFrame,
  Input,
  MetricValue,
  SegmentedControl,
  Sidenote,
  Skeleton,
  StrategyGlyph,
} from '../components/schematic/SchematicPrimitives';
import { Scrub } from '../components/schematic/Scrub';

const SAMPLE_QUERIES = [
  'Which film director won the Academy Award for a movie filmed in New Zealand?',
  'How do transformer attention heads localize syntax in long scientific papers?',
  'What is the difference between a Roth IRA and a traditional 401k contribution limit?',
];

const STRAT_FAM: Record<string, StrategyFamily> = {
  bm25_default: 'lexical',
  dense_bge_small: 'dense',
  hybrid_zscore_bge: 'hybrid',
  hybrid_rrf_bge_rerank: 'reranked',
};

export const RouterLabScreen: React.FC = () => {
  const [queryText, setQueryText] = useState(SAMPLE_QUERIES[0]);
  const [penalty, setPenalty] = useState(0.015);
  const [umapColor, setUmapColor] = useState<'oracle_strategy' | 'routed_strategy'>('oracle_strategy');

  const datasetsFilter = useCrossfilterStore((s) => s.datasets);
  const toggleDataset = useCrossfilterStore((s) => s.toggleDataset);

  const { data: routerData, isLoading } = useQuery({ queryKey: ['router'], queryFn: api.router });
  const pred = useMutation({ mutationFn: () => api.routerPredict(queryText, penalty) });

  const umapPoints = useMemo(() => {
    const raw = (routerData?.umap_points as Array<Record<string, unknown>> | undefined) ?? [];
    const filtered = datasetsFilter.length > 0 ? raw.filter((pt) => datasetsFilter.includes(String(pt.dataset))) : raw;
    const step = Math.max(1, Math.floor(filtered.length / 400));
    return filtered.filter((_, i) => i % step === 0);
  }, [routerData, datasetsFilter]);

  const topFeatures = ((routerData?.top_features as Array<{ feature: string; importance: number }> | undefined) ?? []).slice(0, 10);
  const lodoRows = (routerData?.lodo_generalization as Array<Record<string, unknown>> | undefined) ?? [];
  const headline = (routerData?.headline_models as Record<string, Record<string, unknown>> | undefined) ?? {};
  const ridge = headline['ridge_lam0.015'];

  if (isLoading) return <Skeleton className="h-96 w-full" />;

  return (
    <div className="space-y-6 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Learned Query Router · 3,643 Pooled Test Queries · Uncertainty Numerals (F7)
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Router Lab</h1>
      </header>

      {/* Fig 6.1 — Live Query Router Inference + Scrubbable Lambda */}
      <FigureFrame
        figNumber="FIG. 6.1"
        title="Live Strategy Prediction & Latency Penalty"
        caption="Runs live inference on the committed 248 KB LightGBM text-only router (artifacts/router_model.joblib). Scrub λ to trade expected nDCG@10 against latency."
        sidenote={
          <Sidenote index="1" title="Pooled Ridge Winner">
            With stage-1 features, Ridge (λ=0.015) scores{' '}
            <strong>{ridge ? Number(ridge['ndcg@10']).toFixed(4) : '0.5282'}</strong> vs best single 0.5179 (p=0.0010)
            and cuts latency by 37.7%.
          </Sidenote>
        }
      >
        <div className="space-y-4">
          {ridge && (
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Ridge Router (λ=0.015)</span>
                <div className="mt-1">
                  <MetricValue
                    value={Number(ridge['ndcg@10'])}
                    ciLow={Number(ridge.ci_low)}
                    ciHigh={Number(ridge.ci_high)}
                  />
                </div>
                <span className="font-mono-tech text-[11px] text-[var(--signal-found)]">
                  +0.0103 vs single · 74.1 ms (−37.7%)
                </span>
              </div>
              <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Best Single (Rerank)</span>
                <div className="mt-1 font-metric-var text-xl font-semibold">0.5179</div>
                <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">119.0 ms mean latency</span>
              </div>
              <div className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                <span className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Per-Query Oracle</span>
                <div className="mt-1 font-metric-var text-xl font-semibold">0.5850</div>
                <span className="font-mono-tech text-[11px] text-[var(--ink-2)]">
                  Ridge closes {Number(ridge.oracle_gap_closed_pct).toFixed(1)}% of gap
                </span>
              </div>
            </div>
          )}

          <div className="space-y-2 border border-[var(--rule-strong)] bg-[var(--bg-paper)] p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span>
                Penalty weight{' '}
                <Scrub
                  label="Latency penalty lambda"
                  value={penalty}
                  onChange={setPenalty}
                  min={0}
                  max={0.08}
                  step={0.005}
                  snapToGrid={false}
                  format={(v) => `λ=${v.toFixed(3)}`}
                />
              </span>
              <div className="flex gap-1">
                {SAMPLE_QUERIES.map((sq, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => setQueryText(sq)}
                    className="border border-[var(--rule)] bg-[var(--bg-well)] px-2 py-0.5 font-mono-tech text-[10px] cursor-pointer"
                  >
                    Sample {i + 1}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-col gap-2 sm:flex-row">
              <Input
                value={queryText}
                onChange={(e) => setQueryText(e.target.value)}
                aria-label="Query text for router"
              />
              <Button variant="primary" onClick={() => pred.mutate()} data-testid="router-predict-btn">
                {pred.isPending ? 'Scoring...' : 'Predict Strategy'}
              </Button>
            </div>

            {pred.data && (
              <div className="border-t border-[var(--rule)] pt-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-mono-tech text-xs">
                    <span>Recommended:</span>
                    <strong>{pred.data.recommended_label}</strong>
                    <StrategyGlyph family={pred.data.recommended_family} />
                  </div>
                  <span className="font-mono-tech text-xs text-[var(--ink-2)]">
                    Est. {pred.data.expected_latency_ms} ms · Router {pred.data.inference_ms} ms
                  </span>
                </div>
                <div className="mt-2 grid gap-2 sm:grid-cols-4 font-mono-tech text-[11px]">
                  {Object.entries(pred.data.predicted_ndcg10).map(([k, v]) => (
                    <div
                      key={k}
                      className={`border p-2 ${
                        k === pred.data.recommended_strategy
                          ? 'border-[var(--signal-found)] bg-[var(--signal-found-tint)]'
                          : 'border-[var(--rule)] bg-[var(--bg-well)]'
                      }`}
                    >
                      <div className="truncate font-semibold">{k}</div>
                      <div>pred: {v.toFixed(4)}</div>
                      <div className="text-[var(--ink-3)]">util: {pred.data.utility_scores[k]?.toFixed(4)}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </FigureFrame>

      {/* Fig 6.2 — 2D Query UMAP + Feature Importances */}
      <FigureFrame
        figNumber="FIG. 6.2"
        title="2D UMAP of Test Queries & Feature Importances"
        caption="BGE query embeddings projected via UMAP, coloured by oracle or routed strategy. Stage-1 score dispersion outranks raw query text features."
        sidenote={
          <Sidenote index="2" title="Crossfilter">
            Click a dataset row in the LODO table below to crossfilter the UMAP query projection.
          </Sidenote>
        }
        actions={
          <SegmentedControl
            ariaLabel="UMAP color field"
            value={umapColor}
            onChange={setUmapColor}
            options={[
              { value: 'oracle_strategy', label: 'Oracle Winner' },
              { value: 'routed_strategy', label: 'Routed Choice' },
            ]}
          />
        }
      >
        <div className="grid gap-4 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <ChartWithTableToggle
              ariaLabel={`2D UMAP scatter of ${umapPoints.length} test queries coloured by ${umapColor}`}
              plot={
                <div className="w-full overflow-x-auto border border-[var(--rule)] bg-[var(--bg-paper)]">
                  <svg viewBox="0 0 460 280" className="block h-auto min-w-[360px] w-full">
                    {(() => {
                      const pad = { top: 14, right: 16, bottom: 34, left: 40 };
                      const pw = 460 - pad.left - pad.right;
                      const ph = 280 - pad.top - pad.bottom;
                      const xs = umapPoints.map((p) => Number(p.x));
                      const ys = umapPoints.map((p) => Number(p.y));
                      const xMin = Math.min(...xs, 0);
                      const xMax = Math.max(...xs, 1);
                      const yMin = Math.min(...ys, 0);
                      const yMax = Math.max(...ys, 1);
                      const sx = (v: number) => pad.left + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
                      const sy = (v: number) => pad.top + ph - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

                      return (
                        <>
                          {umapPoints.map((pt, i) => {
                            const fam = STRAT_FAM[String(pt[umapColor])] || 'hybrid';
                            return (
                              <circle
                                key={i}
                                cx={sx(Number(pt.x))}
                                cy={sy(Number(pt.y))}
                                r={2.6}
                                fill={STRATEGY_META[fam].penVar}
                                fillOpacity={0.78}
                              >
                                <title>{`${String(pt.dataset).toUpperCase()} · ${String(pt.query_preview)} (${String(pt[umapColor])})`}</title>
                              </circle>
                            );
                          })}
                          <TickAxisX
                            ticks={[{ pos: pad.left, label: 'min' }, { pos: pad.left + pw, label: 'max' }]}
                            y={pad.top + ph}
                            xStart={pad.left}
                            xEnd={pad.left + pw}
                            axisLabel="UMAP-1 (embedding proximity only)"
                          />
                          <TickAxisY
                            ticks={[{ pos: pad.top + ph, label: 'min' }, { pos: pad.top, label: 'max' }]}
                            x={pad.left}
                            yStart={pad.top}
                            yEnd={pad.top + ph}
                            axisLabel="UMAP-2"
                          />
                        </>
                      );
                    })()}
                  </svg>
                </div>
              }
              table={
                <table className="w-full border-collapse text-left font-mono-tech text-xs">
                  <thead>
                    <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                      <th className="py-1 pr-2">Dataset</th>
                      <th className="py-1 pr-2">Oracle</th>
                      <th className="py-1">Routed</th>
                    </tr>
                  </thead>
                  <tbody>
                    {umapPoints.slice(0, 15).map((pt, i) => (
                      <tr key={i} className="border-b border-[var(--rule)]">
                        <td className="py-1 pr-2 uppercase">{String(pt.dataset)}</td>
                        <td className="py-1 pr-2">{String(pt.oracle_strategy)}</td>
                        <td className="py-1">{String(pt.routed_strategy)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              }
            />
          </div>

          <div className="space-y-1.5 lg:col-span-5">
            <p className="font-mono-tech text-[10px] uppercase text-[var(--ink-3)]">Top Feature Importances</p>
            {topFeatures.map((f) => (
              <div key={f.feature} className="space-y-0.5 font-mono-tech text-[11px]">
                <div className="flex justify-between">
                  <span>{f.feature}</span>
                  <span>{(f.importance * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2 w-full border border-[var(--rule)] bg-[var(--bg-well)]">
                  <div className="h-full bg-[var(--pen-routed)]" style={{ width: `${Math.min(100, f.importance * 1800)}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </FigureFrame>

      {/* Fig 6.3 — Leave-One-Dataset-Out Generalization */}
      <FigureFrame
        figNumber="FIG. 6.3"
        title="Leave-One-Dataset-Out (LODO) Generalization"
        caption="Zero-shot routing on each unseen dataset. Click a dataset row to toggle global crossfilter scope."
        sidenote={
          <Sidenote index="3" title="Negative Result">
            Short-passage corpora cannot teach 512-token long-document truncation, causing a −0.0477 drop on held-out Qasper.
          </Sidenote>
        }
      >
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left font-mono-tech text-xs">
            <thead>
              <tr className="border-b border-[var(--rule-strong)] text-[var(--ink-3)]">
                <th className="py-1.5 pr-3">Held-Out Dataset</th>
                <th className="py-1.5 pr-3">Best Single</th>
                <th className="py-1.5 pr-3">LODO Router</th>
                <th className="py-1.5 pr-3">Delta</th>
                <th className="py-1.5 pr-3">Oracle</th>
                <th className="py-1.5">Mean Latency</th>
              </tr>
            </thead>
            <tbody>
              {lodoRows.map((r) => {
                const ds = String(r.held_out_dataset);
                const delta = Number(r.delta_vs_best_single);
                const active = datasetsFilter.includes(ds);
                return (
                  <tr
                    key={ds}
                    onClick={() => toggleDataset(ds, 'router')}
                    className={`border-b border-[var(--rule)] cursor-pointer ${
                      active ? 'bg-[var(--bg-well)] font-semibold' : 'hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <td className="py-2 pr-3 uppercase">{ds}</td>
                    <td className="py-2 pr-3">{Number(r['best_single_ndcg@10']).toFixed(4)}</td>
                    <td className="py-2 pr-3">{Number(r['lodo_router_ndcg@10']).toFixed(4)}</td>
                    <td
                      className="py-2 pr-3 font-semibold"
                      style={{ color: delta >= -0.01 ? 'var(--signal-found)' : 'var(--signal-lost)' }}
                    >
                      {delta >= 0 ? '+' : ''}{delta.toFixed(4)}
                    </td>
                    <td className="py-2 pr-3 text-[var(--ink-3)]">{Number(r['oracle_ndcg@10']).toFixed(4)}</td>
                    <td className="py-2">{Number(r.mean_latency_ms).toFixed(1)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </FigureFrame>
    </div>
  );
};

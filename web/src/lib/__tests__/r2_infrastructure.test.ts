import { beforeEach, describe, expect, it } from 'vitest';
import { fuzzyScore, parseStructuredCommand } from '../commandParser';
import { isValueEvaluated, snapToEvaluated, stepScrubValue } from '../scrub';
import {
  countActiveFilters,
  matchesPipelineFilter,
  queriesInScope,
  TOTAL_TEST_QUERIES,
  useCrossfilterStore,
} from '../../store/useCrossfilterStore';

describe('F1 Scrub math & evaluated grid snapping', () => {
  const grid = [128, 256, 512];

  it('snaps off-grid values to nearest evaluated point and flags estimates', () => {
    const exact = snapToEvaluated(256, grid);
    expect(exact.value).toBe(256);
    expect(exact.isEstimated).toBe(false);

    const off = snapToEvaluated(300, grid);
    expect(off.value).toBe(256);
    expect(off.isEstimated).toBe(true);
    expect(isValueEvaluated(300, grid)).toBe(false);
    expect(isValueEvaluated(512, grid)).toBe(true);
  });

  it('steps through evaluated values with arrow and Shift-arrow steps', () => {
    expect(stepScrubValue(128, 1, false, { min: 128, max: 512, step: 1, evaluatedValues: grid })).toBe(256);
    expect(stepScrubValue(128, 1, true, { min: 128, max: 512, step: 1, evaluatedValues: grid })).toBe(512);
    expect(stepScrubValue(128, -1, false, { min: 128, max: 512, step: 1, evaluatedValues: grid })).toBe(128);
  });
});

describe('F2 Command palette parser & fuzzy scoring', () => {
  it('parses compare, query, metric, dimmer, and export commands', () => {
    const cmp = parseStructuredCommand('compare bm25 hybrid on fiqa');
    expect(cmp).toMatchObject({
      type: 'compare',
      pipelineA: 'bm25_default',
      pipelineB: 'hybrid_zscore_bge',
      dataset: 'fiqa',
    });

    const q = parseStructuredCommand('go to query 5adcf48e5542992c1e3a24d4');
    expect(q).toMatchObject({ type: 'goto_query', queryId: '5adcf48e5542992c1e3a24d4' });

    const m = parseStructuredCommand('set metric ndcg@10');
    expect(m).toMatchObject({ type: 'set_metric', metric: 'ndcg@10' });

    const d = parseStructuredCommand('dimmer 50');
    expect(d).toMatchObject({ type: 'set_dimmer', dimmer: 0.5 });

    const exp = parseStructuredCommand('export notebook');
    expect(exp).toMatchObject({ type: 'export_board' });
  });

  it('ranks exact prefix matches above loose subsequence matches', () => {
    expect(fuzzyScore('arena', 'Arena Leaderboard')).toBeGreaterThan(fuzzyScore('al', 'Arena Leaderboard'));
    expect(fuzzyScore('zzzz', 'Arena Leaderboard')).toBe(0);
  });
});

describe('F13 Crossfilter store & query scope accounting', () => {
  beforeEach(() => {
    useCrossfilterStore.getState().clearAll();
  });

  it('tracks active filters, query scope counts, and pipeline matching', () => {
    const st = useCrossfilterStore.getState();
    expect(queriesInScope([])).toBe(TOTAL_TEST_QUERIES);
    expect(countActiveFilters(st)).toBe(0);

    st.toggleDataset('fiqa', 'pareto');
    st.toggleDataset('hotpotqa', 'pareto');
    st.toggleFamily('hybrid', 'pareto');
    st.setLatencyRange([0, 70], 'pareto');

    const cur = useCrossfilterStore.getState();
    expect(queriesInScope(cur.datasets)).toBe(1648);
    expect(countActiveFilters(cur)).toBe(4);
    expect(matchesPipelineFilter({ family: 'hybrid', latency_p95_ms: 57.9, 'ndcg@10': 0.5293 }, cur)).toBe(true);
    expect(matchesPipelineFilter({ family: 'reranked', latency_p95_ms: 119.0, 'ndcg@10': 0.526 }, cur)).toBe(false);

    cur.clearAll();
    expect(countActiveFilters(useCrossfilterStore.getState())).toBe(0);
  });
});

/** Pure direct-manipulation math for F1 <Scrub />: snapping to evaluated grid values vs marked estimates. */

export interface ScrubSnapResult {
  value: number;
  nearestEvaluated: number;
  isEstimated: boolean;
}

export function snapToEvaluated(
  raw: number,
  evaluatedValues: readonly number[],
  tolerance = 1e-6,
): ScrubSnapResult {
  if (evaluatedValues.length === 0) {
    return { value: raw, nearestEvaluated: raw, isEstimated: false };
  }
  let best = evaluatedValues[0];
  let bestDist = Math.abs(raw - best);
  for (let i = 1; i < evaluatedValues.length; i++) {
    const dist = Math.abs(raw - evaluatedValues[i]);
    if (dist < bestDist) {
      bestDist = dist;
      best = evaluatedValues[i];
    }
  }
  return {
    value: best,
    nearestEvaluated: best,
    isEstimated: bestDist > tolerance,
  };
}

export function isValueEvaluated(
  val: number,
  evaluatedValues?: readonly number[],
  tolerance = 1e-6,
): boolean {
  if (!evaluatedValues || evaluatedValues.length === 0) return true;
  return evaluatedValues.some((v) => Math.abs(v - val) <= tolerance);
}

export interface StepOptions {
  min: number;
  max: number;
  step: number;
  bigStep?: number;
  evaluatedValues?: readonly number[];
  snapToGrid?: boolean;
}

export function stepScrubValue(
  current: number,
  direction: 1 | -1,
  big: boolean,
  opts: StepOptions,
): number {
  const { min, max, step, bigStep = step * 5, evaluatedValues, snapToGrid = true } = opts;

  if (snapToGrid && evaluatedValues && evaluatedValues.length > 0) {
    const sorted = [...evaluatedValues].sort((a, b) => a - b);
    const snapped = snapToEvaluated(current, sorted).value;
    const idx = sorted.findIndex((v) => Math.abs(v - snapped) <= 1e-6);
    const deltaIdx = big ? direction * 2 : direction;
    const nextIdx = Math.max(0, Math.min(sorted.length - 1, (idx < 0 ? 0 : idx) + deltaIdx));
    return sorted[nextIdx];
  }

  const delta = (big ? bigStep : step) * direction;
  const raw = current + delta;
  const rounded = Math.round(raw / step) * step;
  return Math.max(min, Math.min(max, Number(rounded.toFixed(6))));
}

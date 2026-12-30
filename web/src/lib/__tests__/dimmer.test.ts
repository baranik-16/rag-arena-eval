import { describe, expect, it } from 'vitest';
import { computeDimmerTokens } from '../dimmer';

describe('ThemeDimmer AA contrast guarantee', () => {
  it('maintains WCAG AA (>= 4.5:1) for body and secondary ink at every dimmer step 0..1', () => {
    for (let i = 0; i <= 50; i++) {
      const d = Number((i * 0.02).toFixed(2));
      const tok = computeDimmerTokens(d);
      expect(tok.approxLuminance.bodyContrast).toBeGreaterThanOrEqual(4.5);
      expect(tok.approxLuminance.secondaryContrast).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('switches polarity cleanly between paper (<0.5) and slate (>=0.5)', () => {
    expect(computeDimmerTokens(0).polarity).toBe('paper');
    expect(computeDimmerTokens(0.48).polarity).toBe('paper');
    expect(computeDimmerTokens(0.5).polarity).toBe('slate');
    expect(computeDimmerTokens(1).polarity).toBe('slate');
  });
});

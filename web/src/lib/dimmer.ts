/**
 * F5 — Continuous Theme Dimmer (Paper <-> Slate) with WCAG AA Contrast Guarantee.
 *
 * Maps dimmer t in [0, 1] onto Paper (t in [0, 0.48]) and Slate (t in [0.52, 1.0])
 * with a calibrated contrast-safe polarity crossover at 0.50 so body ink (>= 4.5:1)
 * and secondary ink (>= 4.5:1) never enter a muddy grey-on-grey zone.
 */

export const DIMMER_STORAGE_KEY = 'ragarena-dimmer';
export const STOP_MOTION_STORAGE_KEY = 'ragarena-stop-motion';

export interface DimmerTokens {
  dimmer: number;
  polarity: 'paper' | 'slate';
  label: string;
  vars: Record<string, string>;
  approxLuminance: {
    paper: number;
    ink1: number;
    ink2: number;
    bodyContrast: number;
    secondaryContrast: number;
  };
}

/** Approximate WCAG relative luminance from OKLCH lightness L (for near-neutral chroma). */
export function oklchLightnessToLuminance(L: number): number {
  const c = Math.max(0, Math.min(1, L));
  // OKLab L ≈ Y^(1/3) for achromatic / low-chroma tones
  return c * c * c;
}

export function wcagContrast(lumA: number, lumB: number): number {
  const hi = Math.max(lumA, lumB);
  const lo = Math.min(lumA, lumB);
  return (hi + 0.05) / (lo + 0.05);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function clampDimmer(raw: number): number {
  if (!Number.isFinite(raw)) return 0;
  return Math.max(0, Math.min(1, Math.round(raw * 100) / 100));
}

export function computeDimmerTokens(rawDimmer: number): DimmerTokens {
  const d = clampDimmer(rawDimmer);
  const isSlate = d >= 0.5;

  if (!isSlate) {
    // Paper zone: t in [0, 1] across dimmer [0, 0.48]
    const t = Math.min(1, d / 0.48);
    const bgPaperL = lerp(0.975, 0.892, t);
    const bgPanelL = lerp(0.992, 0.916, t);
    const bgWellL = lerp(0.946, 0.858, t);
    const bgHoverL = lerp(0.922, 0.828, t);

    const ink1L = lerp(0.175, 0.145, t);
    const ink2L = lerp(0.355, 0.310, t);
    const ink3L = lerp(0.455, 0.395, t);
    const ruleL = lerp(0.815, 0.720, t);
    const ruleStrongL = lerp(0.550, 0.460, t);

    const paperLum = oklchLightnessToLuminance(bgPaperL);
    const ink1Lum = oklchLightnessToLuminance(ink1L);
    const ink2Lum = oklchLightnessToLuminance(ink2L);

    return {
      dimmer: d,
      polarity: 'paper',
      label: d === 0 ? 'Paper (0%)' : `Warm Paper (${Math.round(d * 100)}%)`,
      vars: {
        '--bg-paper': `oklch(${bgPaperL.toFixed(3)} 0.009 86)`,
        '--bg-panel': `oklch(${bgPanelL.toFixed(3)} 0.005 86)`,
        '--bg-well': `oklch(${bgWellL.toFixed(3)} 0.011 84)`,
        '--bg-hover': `oklch(${bgHoverL.toFixed(3)} 0.012 82)`,
        '--ink-1': `oklch(${ink1L.toFixed(3)} 0.012 245)`,
        '--ink-2': `oklch(${ink2L.toFixed(3)} 0.012 245)`,
        '--ink-3': `oklch(${ink3L.toFixed(3)} 0.010 245)`,
        '--rule': `oklch(${ruleL.toFixed(3)} 0.010 82)`,
        '--rule-strong': `oklch(${ruleStrongL.toFixed(3)} 0.014 245)`,
        '--focus-outline': 'oklch(0.44 0.16 252)',
        '--signal-found': 'oklch(0.42 0.13 156)',
        '--signal-found-tint': `oklch(${lerp(0.935, 0.855, t).toFixed(3)} 0.035 156)`,
        '--signal-lost': 'oklch(0.45 0.17 24)',
        '--signal-lost-tint': `oklch(${lerp(0.940, 0.860, t).toFixed(3)} 0.035 24)`,
        '--signal-warn': 'oklch(0.47 0.14 70)',
        '--signal-warn-tint': `oklch(${lerp(0.940, 0.865, t).toFixed(3)} 0.035 75)`,
        '--pen-lexical': 'oklch(0.45 0.13 56)',
        '--pen-dense': 'oklch(0.42 0.15 256)',
        '--pen-hybrid': 'oklch(0.42 0.13 162)',
        '--pen-reranked': 'oklch(0.43 0.15 304)',
        '--pen-finetuned': 'oklch(0.44 0.16 18)',
        '--pen-routed': 'oklch(0.42 0.12 212)',
        '--grain-opacity': '0.032',
      },
      approxLuminance: {
        paper: Number(paperLum.toFixed(4)),
        ink1: Number(ink1Lum.toFixed(4)),
        ink2: Number(ink2Lum.toFixed(4)),
        bodyContrast: Number(wcagContrast(paperLum, ink1Lum).toFixed(2)),
        secondaryContrast: Number(wcagContrast(paperLum, ink2Lum).toFixed(2)),
      },
    };
  }

  // Slate zone: t in [0, 1] across dimmer [0.52, 1.0]
  const t = Math.max(0, (d - 0.52) / 0.48);
  const bgPaperL = lerp(0.255, 0.160, t);
  const bgPanelL = lerp(0.285, 0.192, t);
  const bgWellL = lerp(0.220, 0.132, t);
  const bgHoverL = lerp(0.320, 0.232, t);

  const ink1L = lerp(0.960, 0.945, t);
  const ink2L = lerp(0.815, 0.780, t);
  const ink3L = lerp(0.700, 0.655, t);
  const ruleL = lerp(0.400, 0.315, t);
  const ruleStrongL = lerp(0.580, 0.505, t);

  const paperLum = oklchLightnessToLuminance(bgPaperL);
  const ink1Lum = oklchLightnessToLuminance(ink1L);
  const ink2Lum = oklchLightnessToLuminance(ink2L);

  return {
    dimmer: d,
    polarity: 'slate',
    label: d === 1 ? 'Slate (100%)' : `Dim Slate (${Math.round(d * 100)}%)`,
    vars: {
      '--bg-paper': `oklch(${bgPaperL.toFixed(3)} 0.015 245)`,
      '--bg-panel': `oklch(${bgPanelL.toFixed(3)} 0.015 245)`,
      '--bg-well': `oklch(${bgWellL.toFixed(3)} 0.014 245)`,
      '--bg-hover': `oklch(${bgHoverL.toFixed(3)} 0.016 245)`,
      '--ink-1': `oklch(${ink1L.toFixed(3)} 0.008 240)`,
      '--ink-2': `oklch(${ink2L.toFixed(3)} 0.010 240)`,
      '--ink-3': `oklch(${ink3L.toFixed(3)} 0.010 240)`,
      '--rule': `oklch(${ruleL.toFixed(3)} 0.016 245)`,
      '--rule-strong': `oklch(${ruleStrongL.toFixed(3)} 0.018 245)`,
      '--focus-outline': 'oklch(0.76 0.14 162)',
      '--signal-found': 'oklch(0.76 0.15 156)',
      '--signal-found-tint': `oklch(${lerp(0.32, 0.24, t).toFixed(3)} 0.055 156)`,
      '--signal-lost': 'oklch(0.74 0.17 24)',
      '--signal-lost-tint': `oklch(${lerp(0.32, 0.24, t).toFixed(3)} 0.060 24)`,
      '--signal-warn': 'oklch(0.78 0.14 78)',
      '--signal-warn-tint': `oklch(${lerp(0.33, 0.25, t).toFixed(3)} 0.055 75)`,
      '--pen-lexical': 'oklch(0.79 0.14 68)',
      '--pen-dense': 'oklch(0.76 0.14 252)',
      '--pen-hybrid': 'oklch(0.77 0.14 162)',
      '--pen-reranked': 'oklch(0.78 0.15 304)',
      '--pen-finetuned': 'oklch(0.76 0.16 22)',
      '--pen-routed': 'oklch(0.77 0.12 210)',
      '--grain-opacity': '0.022',
    },
    approxLuminance: {
      paper: Number(paperLum.toFixed(4)),
      ink1: Number(ink1Lum.toFixed(4)),
      ink2: Number(ink2Lum.toFixed(4)),
      bodyContrast: Number(wcagContrast(paperLum, ink1Lum).toFixed(2)),
      secondaryContrast: Number(wcagContrast(paperLum, ink2Lum).toFixed(2)),
    },
  };
}

export function getInitialDimmer(): number {
  if (typeof window === 'undefined') return 0;
  try {
    const raw = localStorage.getItem(DIMMER_STORAGE_KEY);
    if (raw !== null && !Number.isNaN(Number(raw))) {
      return clampDimmer(Number(raw));
    }
  } catch {
    // ignore storage errors
  }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 1 : 0;
}

export function getInitialStopMotion(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const saved = localStorage.getItem(STOP_MOTION_STORAGE_KEY);
    if (saved === 'true') return true;
    if (saved === 'false') return false;
  } catch {
    // ignore
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export function applyDimmerToDocument(rawDimmer: number): DimmerTokens {
  const tokens = computeDimmerTokens(rawDimmer);
  if (typeof document !== 'undefined') {
    const root = document.documentElement;
    root.dataset.theme = tokens.polarity === 'slate' ? 'dark' : 'light';
    root.dataset.dimmer = tokens.dimmer.toFixed(2);
    root.style.colorScheme = tokens.polarity === 'slate' ? 'dark' : 'light';
    for (const [k, v] of Object.entries(tokens.vars)) {
      root.style.setProperty(k, v);
    }
  }
  try {
    localStorage.setItem(DIMMER_STORAGE_KEY, String(tokens.dimmer));
  } catch {
    // ignore
  }
  return tokens;
}

export function applyStopMotionToDocument(stopped: boolean): void {
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.stopMotion = stopped ? 'true' : 'false';
  }
  try {
    localStorage.setItem(STOP_MOTION_STORAGE_KEY, String(stopped));
  } catch {
    // ignore
  }
}

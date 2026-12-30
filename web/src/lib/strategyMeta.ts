import {
  Compass,
  Cpu,
  Flame,
  GitMerge,
  MagnifyingGlass,
  Sparkle,
  Stack,
  type Icon as PhosphorIcon,
} from '@phosphor-icons/react';
import type { StrategyFamily } from './api';

export type MarkerShape = 'circle' | 'square' | 'diamond' | 'triangle' | 'cross' | 'hexagon';

export interface StrategyVisualSpec {
  label: string;
  penVar: string;
  marker: MarkerShape;
  dashArray: string;
  icon: PhosphorIcon;
}

export const STRATEGY_META: Record<StrategyFamily, StrategyVisualSpec> = {
  lexical: {
    label: 'Lexical',
    penVar: 'var(--pen-lexical)',
    marker: 'square',
    dashArray: '4 3',
    icon: MagnifyingGlass,
  },
  dense: {
    label: 'Dense',
    penVar: 'var(--pen-dense)',
    marker: 'circle',
    dashArray: '2 2',
    icon: Cpu,
  },
  hybrid: {
    label: 'Hybrid',
    penVar: 'var(--pen-hybrid)',
    marker: 'diamond',
    dashArray: 'none',
    icon: GitMerge,
  },
  reranked: {
    label: 'Reranked',
    penVar: 'var(--pen-reranked)',
    marker: 'triangle',
    dashArray: '7 2 2 2',
    icon: Stack,
  },
  finetuned: {
    label: 'Fine-Tuned',
    penVar: 'var(--pen-finetuned)',
    marker: 'cross',
    dashArray: '6 3',
    icon: Flame,
  },
  routed: {
    label: 'Routed',
    penVar: 'var(--pen-routed)',
    marker: 'hexagon',
    dashArray: '3 2',
    icon: Compass,
  },
  chunked: {
    label: 'Chunked',
    penVar: 'var(--pen-hybrid)',
    marker: 'diamond',
    dashArray: '5 2',
    icon: Stack,
  },
  oracle: {
    label: 'Oracle',
    penVar: 'var(--signal-found)',
    marker: 'circle',
    dashArray: 'none',
    icon: Sparkle,
  },
};

export function trustPenColor(score: number): string {
  if (score >= 0.8) return 'var(--signal-found)';
  if (score >= 0.5) return 'var(--signal-warn)';
  return 'var(--signal-lost)';
}

export function computeUncertaintyAxes(ciWidth: number | null | undefined): {
  wght: number;
  wdth: number;
  precisionLabel: string;
} {
  if (ciWidth === null || ciWidth === undefined || !Number.isFinite(ciWidth)) {
    return { wght: 540, wdth: 96, precisionLabel: 'point estimate' };
  }
  const norm = Math.max(0, Math.min(1, (ciWidth - 0.01) / 0.07));
  const wght = Math.round(760 - norm * 400);
  const wdth = Math.round(84 + norm * 32);
  const precisionLabel = norm < 0.33 ? 'narrow CI' : norm < 0.66 ? 'moderate CI' : 'wide CI';
  return { wght, wdth, precisionLabel };
}

import {
  Compass,
  Cpu,
  Flame,
  GitMerge,
  Layers,
  Search,
  Sparkles,
  type LucideIcon,
} from 'lucide-react';
import type { StrategyFamily } from './api';

export const STRATEGY_META: Record<
  StrategyFamily,
  { label: string; colorVar: string; softVar: string; inkVar: string; icon: LucideIcon }
> = {
  lexical: {
    label: 'Lexical',
    colorVar: 'var(--strat-lexical)',
    softVar: 'var(--strat-lexical-soft)',
    inkVar: 'var(--strat-lexical-ink)',
    icon: Search,
  },
  dense: {
    label: 'Dense',
    colorVar: 'var(--strat-dense)',
    softVar: 'var(--strat-dense-soft)',
    inkVar: 'var(--strat-dense-ink)',
    icon: Cpu,
  },
  hybrid: {
    label: 'Hybrid',
    colorVar: 'var(--strat-hybrid)',
    softVar: 'var(--strat-hybrid-soft)',
    inkVar: 'var(--strat-hybrid-ink)',
    icon: GitMerge,
  },
  reranked: {
    label: 'Reranked',
    colorVar: 'var(--strat-reranked)',
    softVar: 'var(--strat-reranked-soft)',
    inkVar: 'var(--strat-reranked-ink)',
    icon: Layers,
  },
  finetuned: {
    label: 'Fine-Tuned',
    colorVar: 'var(--strat-finetuned)',
    softVar: 'var(--strat-finetuned-soft)',
    inkVar: 'var(--strat-finetuned-ink)',
    icon: Flame,
  },
  routed: {
    label: 'Routed',
    colorVar: 'var(--strat-routed)',
    softVar: 'var(--strat-routed-soft)',
    inkVar: 'var(--strat-routed-ink)',
    icon: Compass,
  },
  chunked: {
    label: 'Chunked',
    colorVar: 'var(--strat-hybrid)',
    softVar: 'var(--strat-hybrid-soft)',
    inkVar: 'var(--strat-hybrid-ink)',
    icon: Layers,
  },
  oracle: {
    label: 'Oracle',
    colorVar: 'var(--ev-found)',
    softVar: 'var(--ev-found-bg)',
    inkVar: 'var(--ev-found)',
    icon: Sparkles,
  },
};

export function trustColor(score: number): string {
  if (score >= 0.8) return 'var(--trust-high)';
  if (score >= 0.5) return 'var(--trust-mid)';
  return 'var(--trust-low)';
}

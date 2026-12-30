import React, { useEffect, useState } from 'react';
import { prefersReducedMotion } from '../../lib/theme';

const GLYPHS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789%·#';

export interface DecodeTextProps {
  text: string;
  durationMs?: number;
  className?: string;
  as?: 'span' | 'h1' | 'h2' | 'h3' | 'div';
  italicWord?: string;
}

/**
 * rAF-based left-to-right text decode animation (700-900ms).
 * Preserves aria-label with the final resolved string and disables under prefers-reduced-motion.
 */
export const DecodeText: React.FC<DecodeTextProps> = ({
  text,
  durationMs = 800,
  className = '',
  as: Tag = 'span',
  italicWord,
}) => {
  const [display, setDisplay] = useState(text);

  useEffect(() => {
    if (prefersReducedMotion()) {
      setDisplay(text);
      return;
    }

    let rafId = 0;
    const start = performance.now();
    const len = text.length;

    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / durationMs);
      const lockedCount = Math.floor(progress * len);
      let out = '';
      for (let i = 0; i < len; i++) {
        const ch = text[i];
        if (i < lockedCount || ch === ' ' || ch === '?' || ch === '.' || ch === ',') {
          out += ch;
        } else {
          out += GLYPHS[(i * 13 + Math.floor(now / 32)) % GLYPHS.length];
        }
      }
      setDisplay(out);
      if (progress < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        setDisplay(text);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [text, durationMs]);

  // Render optional single italic word in Instrument Serif (e.g. "trust")
  const renderContent = () => {
    if (!italicWord) return display;
    const idx = text.toLowerCase().indexOf(italicWord.toLowerCase());
    if (idx < 0) return display;
    const before = display.slice(0, idx);
    const word = display.slice(idx, idx + italicWord.length);
    const after = display.slice(idx + italicWord.length);
    return (
      <>
        {before}
        <em className="font-serif-italic text-[1.12em] font-normal tracking-normal text-[var(--strat-hybrid-ink)]">
          {word}
        </em>
        {after}
      </>
    );
  };

  return (
    <Tag aria-label={text} className={`inline-block ${className}`}>
      <span aria-hidden="true">{renderContent()}</span>
    </Tag>
  );
};

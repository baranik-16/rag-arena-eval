import React from 'react';
import { motion } from 'framer-motion';
import { prefersReducedMotion } from '../../lib/theme';

export interface MaskRevealProps {
  children: React.ReactNode;
  delay?: number;
  className?: string;
}

/** Clip-path mask reveal for headings, cards, chunk previews, and charts (< 380ms). */
export const MaskReveal: React.FC<MaskRevealProps> = ({ children, delay = 0, className = '' }) => {
  const reduced = prefersReducedMotion();
  return (
    <motion.div
      initial={
        reduced
          ? { opacity: 1 }
          : { opacity: 0, clipPath: 'inset(0% 0% 14% 0% round 12px)', y: 8 }
      }
      animate={{ opacity: 1, clipPath: 'inset(0% 0% 0% 0% round 12px)', y: 0 }}
      transition={{
        duration: reduced ? 0.01 : 0.34,
        delay: reduced ? 0 : delay,
        ease: [0.22, 1, 0.36, 1],
      }}
      className={className}
    >
      {children}
    </motion.div>
  );
};

export interface MaskedScrollerProps extends React.HTMLAttributes<HTMLDivElement> {
  axis?: 'y' | 'x';
}

/** Scroll container with CSS mask-image fades at both ends. */
export const MaskedScroller: React.FC<MaskedScrollerProps> = ({
  axis = 'y',
  className = '',
  children,
  ...rest
}) => (
  <div
    className={`${axis === 'y' ? 'overflow-y-auto masked-scroll-y py-3' : 'overflow-x-auto masked-scroll-x px-2'} ${className}`}
    {...rest}
  >
    {children}
  </div>
);

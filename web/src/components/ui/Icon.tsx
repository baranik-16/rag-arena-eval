import React from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import type { LucideIcon } from 'lucide-react';
import { prefersReducedMotion } from '../../lib/theme';

export type IconSize = 16 | 20 | 24;

export interface IconProps {
  icon: LucideIcon;
  size?: IconSize;
  className?: string;
  'aria-hidden'?: boolean;
}

/** Matched icon weight wrapper: single strokeWidth=1.75 and sizes 16/20/24 only. */
export const Icon: React.FC<IconProps> = ({
  icon: Lucide,
  size = 20,
  className = '',
  'aria-hidden': ariaHidden = true,
}) => <Lucide size={size} strokeWidth={1.75} className={`shrink-0 ${className}`} aria-hidden={ariaHidden} />;

export interface SwapIconProps {
  icon: LucideIcon;
  iconKey: string;
  size?: IconSize;
  className?: string;
}

/** Crossfade + blur icon swap (opacity 0->1, scale 0.85->1, blur 6px->0, 220ms). */
export const SwapIcon: React.FC<SwapIconProps> = ({ icon, iconKey, size = 20, className = '' }) => {
  const reduced = prefersReducedMotion();
  return (
    <span className={`relative inline-flex items-center justify-center ${className}`} style={{ width: size, height: size }}>
      <AnimatePresence mode="wait" initial={false}>
        <motion.span
          key={iconKey}
          initial={reduced ? { opacity: 1 } : { opacity: 0, scale: 0.85, filter: 'blur(6px)' }}
          animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
          exit={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.85, filter: 'blur(6px)' }}
          transition={{ duration: reduced ? 0.05 : 0.22, ease: [0.22, 1, 0.36, 1] }}
          className="inline-flex items-center justify-center"
        >
          <Icon icon={icon} size={size} />
        </motion.span>
      </AnimatePresence>
    </span>
  );
};

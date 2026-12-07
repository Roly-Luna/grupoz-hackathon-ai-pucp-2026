/** Inline 16 px stroke icons (currentColor). */

import type { ReactNode } from 'react';

function Icon({ children, className }: { children: ReactNode; className?: string | undefined }) {
  return (
    <svg
      className={className}
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      style={{ flex: 'none' }}
    >
      {children}
    </svg>
  );
}

export const CalendarIcon = () => (
  <Icon>
    <rect x="2.5" y="3.5" width="11" height="10" rx="2" />
    <path d="M2.5 6.5h11M5.5 2v3M10.5 2v3" />
  </Icon>
);

export const ClockIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="5.5" />
    <path d="M8 5v3l2 1.5" />
  </Icon>
);

export const SlidersIcon = () => (
  <Icon>
    <path d="M3 5h6M12 5h1M3 11h1M7 11h6" />
    <circle cx="10.5" cy="5" r="1.5" />
    <circle cx="5.5" cy="11" r="1.5" />
  </Icon>
);

export const ChevronIcon = () => (
  <Icon className="chevron">
    <path d="M5 6.5l3 3 3-3" />
  </Icon>
);

export const WarnIcon = () => (
  <Icon>
    <path d="M8 2.5l6 11H2z" />
    <path d="M8 6.5v3M8 11.5v.01" />
  </Icon>
);

export const MoonIcon = () => (
  <Icon>
    <path d="M12.5 10A5 5 0 0 1 6 3.5a5 5 0 1 0 6.5 6.5z" />
  </Icon>
);

export const PinIcon = () => (
  <Icon>
    <path d="M8 14s4.5-4.2 4.5-7.5a4.5 4.5 0 0 0-9 0C3.5 9.8 8 14 8 14z" />
    <circle cx="8" cy="6.5" r="1.5" />
  </Icon>
);

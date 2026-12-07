/**
 * Small accessible popover: a trigger button that opens a floating panel (portal, fixed position).
 * Closes on Esc (focus goes back to the trigger), on a click outside and when the content calls close().
 * Light focus trap: focus moves into the panel on open and Tab cycles inside it.
 */

import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';
import s from './ui.module.css';

const FOCUSABLE = 'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
const GAP = 6;
const MARGIN = 8;
/** Before measuring: rendered but invisible (still focusable, unlike visibility: hidden). */
const UNPLACED: CSSProperties = { top: 0, left: 0, opacity: 0, pointerEvents: 'none' };

export interface PopoverProps {
  /** Accessible name of the panel (dialog). */
  label: string;
  /** Content of the trigger button. */
  trigger: ReactNode;
  /** Extra class on the trigger button. */
  triggerClassName?: string;
  /** Tooltip of the trigger. */
  title?: string;
  disabled?: boolean;
  /** Horizontal alignment of the panel against the trigger. */
  align?: 'start' | 'end';
  /** Panel width in px (defaults to the trigger width, at least 240). */
  width?: number;
  children: (close: () => void) => ReactNode;
}

export default function Popover({ label, trigger, triggerClassName, title, disabled, align = 'start', width, children }: PopoverProps) {
  const [open, setOpen] = useState(false);
  const [style, setStyle] = useState<CSSProperties>(UNPLACED);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const panelId = useId();

  const close = useCallback((refocus = true) => {
    setOpen(false);
    if (refocus) triggerRef.current?.focus();
  }, []);

  // Position under the trigger (or above when there is no room), clamped to the viewport.
  const place = useCallback(() => {
    const t = triggerRef.current?.getBoundingClientRect();
    const panel = panelRef.current;
    if (!t || !panel) return;
    const w = width ?? Math.max(240, t.width);
    const h = panel.offsetHeight;
    let left = align === 'end' ? t.right - w : t.left;
    left = Math.max(MARGIN, Math.min(left, window.innerWidth - w - MARGIN));
    let top = t.bottom + GAP;
    if (top + h > window.innerHeight - MARGIN && t.top - GAP - h > MARGIN) top = t.top - GAP - h;
    top = Math.max(MARGIN, Math.min(top, window.innerHeight - h - MARGIN));
    setStyle({ top, left, width: w });
  }, [align, width]);

  useLayoutEffect(() => {
    if (!open) {
      setStyle(UNPLACED);
      return;
    }
    place();
  }, [open, place]);

  useEffect(() => {
    if (!open) return;
    const panel = panelRef.current;
    const first = panel?.querySelector<HTMLElement>('[data-autofocus]') ?? panel?.querySelector<HTMLElement>(FOCUSABLE);
    first?.focus({ preventScroll: true });
    const frame = requestAnimationFrame(() => {
      if (!panel?.contains(document.activeElement)) first?.focus({ preventScroll: true });
    });

    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (panelRef.current?.contains(target) || triggerRef.current?.contains(target)) return;
      close(false);
    };
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.preventDefault();
      close();
    };
    const onReflow = () => place();
    document.addEventListener('pointerdown', onPointerDown, true);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('resize', onReflow);
    window.addEventListener('scroll', onReflow, true);
    const observer = typeof ResizeObserver !== 'undefined' && panel ? new ResizeObserver(onReflow) : null;
    if (observer && panel) observer.observe(panel);
    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener('pointerdown', onPointerDown, true);
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('resize', onReflow);
      window.removeEventListener('scroll', onReflow, true);
      observer?.disconnect();
    };
  }, [open, close, place]);

  const onPanelKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
    if (e.key !== 'Tab') return;
    const items = [...(panelRef.current?.querySelectorAll<HTMLElement>(FOCUSABLE) ?? [])].filter((el) => el.offsetParent !== null);
    if (items.length === 0) return;
    const firstItem = items[0];
    const lastItem = items[items.length - 1];
    if (e.shiftKey && document.activeElement === firstItem) {
      e.preventDefault();
      lastItem.focus();
    } else if (!e.shiftKey && document.activeElement === lastItem) {
      e.preventDefault();
      firstItem.focus();
    }
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={`${s.trigger} ${triggerClassName ?? ''}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        title={title}
        disabled={disabled}
        onClick={() => setOpen((v) => !v)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown' && !open) {
            e.preventDefault();
            setOpen(true);
          }
        }}
      >
        {trigger}
      </button>
      {open
        ? createPortal(
          <div
            ref={panelRef}
            id={panelId}
            role="dialog"
            aria-label={label}
            className={s.panel}
            style={style}
            onKeyDown={onPanelKeyDown}
          >
            {children(() => close())}
          </div>,
          document.body,
        )
        : null}
    </>
  );
}

/**
 * Small-multiple line chart in plain SVG: one y-axis per chart (never dual-axis), a shared x-axis over the forecast
 * hours (Lima local time labels), a synced crosshair driven by the parent (hoverIndex), reference lines (e.g. the
 * 0 °C frost line) and optional wind-direction arrows under the x-axis.
 */

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { hourTicks } from '../../lib/format.ts';
import s from './LineChart.module.css';

export interface LineSeries {
  id: string;
  /** Spanish name for the legend and the tooltip. */
  name: string;
  values: readonly (number | null)[];
  color: string;
  dashed?: boolean;
}

export interface RefLine {
  value: number;
  label: string;
  color: string;
}

export interface LineChartProps {
  title: string;
  unit: string;
  /** ISO valid times of the x positions (same length as every series). */
  times: readonly string[];
  series: readonly LineSeries[];
  digits?: number;
  refLines?: readonly RefLine[];
  /** Values the y domain must include (e.g. 0 so the frost line is visible). */
  includeInDomain?: readonly number[];
  /** Hard bounds of the y domain (e.g. 0 and 100 for RH). */
  yMin?: number;
  yMax?: number;
  hoverIndex: number | null;
  onHoverIndex: (index: number | null) => void;
  /** Click or Enter on an hour (e.g. to make it the app's selected hour). */
  onSelectIndex?: ((index: number) => void) | undefined;
  /** Hour selected elsewhere in the app (highlighted band). */
  activeIndex?: number | null;
  showXAxis?: boolean;
  /** Direction the wind comes FROM, in degrees clockwise from north; arrows point where it goes. */
  directions?: readonly (number | null)[];
  height?: number;
}

const MARGIN = { top: 8, right: 10, left: 34 };

function niceStep(span: number, targetTicks: number): number {
  const raw = span / Math.max(1, targetTicks);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const nice = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return nice * mag;
}

function useWidth<T extends HTMLElement>(fallback: number) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width;
      if (w) setWidth((prev) => (Math.abs(w - prev) > 0.5 ? w : prev));
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

function fmt(value: number | null | undefined, digits: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toLocaleString('es-PE', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export default function LineChart({
  title,
  unit,
  times,
  series,
  digits = 1,
  refLines = [],
  includeInDomain = [],
  yMin,
  yMax,
  hoverIndex,
  onHoverIndex,
  onSelectIndex,
  activeIndex = null,
  showXAxis = true,
  directions,
  height = 150,
}: LineChartProps) {
  const [wrapRef, width] = useWidth<HTMLDivElement>(360);
  // Only the chart under the pointer (or with keyboard focus) shows the tooltip; the synced ones show the crosshair.
  const [owner, setOwner] = useState(false);
  const clipId = useId();
  const n = times.length;
  const multi = series.length > 1;
  const right = multi ? 70 : MARGIN.right;
  const arrowRow = directions ? 20 : 0;
  const bottom = (showXAxis ? 30 : 4) + arrowRow;
  const plotW = Math.max(40, width - MARGIN.left - right);
  const plotH = Math.max(40, height - MARGIN.top - bottom);
  const ticks = useMemo(() => hourTicks(times), [times]);

  const { lo, hi, yTicks } = useMemo(() => {
    const values: number[] = [...includeInDomain];
    for (const line of series) for (const v of line.values) if (v !== null && Number.isFinite(v)) values.push(v);
    for (const ref of refLines) values.push(ref.value);
    let min = values.length ? Math.min(...values) : 0;
    let max = values.length ? Math.max(...values) : 1;
    if (max - min < 1e-6) {
      min -= 1;
      max += 1;
    }
    const step = niceStep(max - min, plotH < 80 ? 2.5 : 4);
    let a = Math.floor(min / step) * step;
    let b = Math.ceil(max / step) * step;
    if (yMin !== undefined) a = Math.max(a, yMin);
    if (yMax !== undefined) b = Math.min(b, yMax);
    const list: number[] = [];
    for (let t = Math.ceil(a / step) * step; t <= b + step * 1e-6; t += step) list.push(Number(t.toFixed(6)));
    return { lo: a, hi: b, yTicks: list };
  }, [series, refLines, includeInDomain, yMin, yMax, plotH]);

  const x = (i: number) => MARGIN.left + ((i + 0.5) / Math.max(1, n)) * plotW;
  const y = (v: number) => MARGIN.top + (1 - (v - lo) / (hi - lo || 1)) * plotH;

  const paths = series.map((line) => {
    let d = '';
    let pen = false;
    line.values.forEach((v, i) => {
      if (v === null || !Number.isFinite(v)) {
        pen = false;
        return;
      }
      d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  });

  const indexAt = (clientX: number, rect: DOMRect) => {
    const px = clientX - rect.left - MARGIN.left;
    const i = Math.floor((px / plotW) * n);
    return Math.min(n - 1, Math.max(0, i));
  };

  const onPointerMove = (e: PointerEvent<SVGRectElement>) => {
    const svg = e.currentTarget.ownerSVGElement;
    if (!svg) return;
    const i = indexAt(e.clientX, svg.getBoundingClientRect());
    if (!owner) setOwner(true);
    if (i !== hoverIndex) onHoverIndex(i);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Enter' && onSelectIndex && hoverIndex !== null) {
      e.preventDefault();
      onSelectIndex(hoverIndex);
      return;
    }
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft' && e.key !== 'Escape') return;
    e.preventDefault();
    setOwner(true);
    if (e.key === 'Escape') return onHoverIndex(null);
    const current = hoverIndex ?? activeIndex ?? 0;
    const next = e.key === 'ArrowRight' ? Math.min(n - 1, current + 1) : Math.max(0, current - 1);
    onHoverIndex(next);
  };

  const readoutIndex = hoverIndex ?? activeIndex;
  const tooltipLeft = hoverIndex !== null ? x(hoverIndex) : 0;
  const flip = tooltipLeft > width * 0.6;
  const description = `${title} en ${unit} durante ${n} horas. ${series
    .map((line) => {
      const vals = line.values.filter((v): v is number => v !== null && Number.isFinite(v));
      return vals.length
        ? `${line.name}: mínimo ${fmt(Math.min(...vals), digits)}, máximo ${fmt(Math.max(...vals), digits)} ${unit}`
        : '';
    })
    .join('. ')}. Usa las flechas para recorrer las horas${onSelectIndex ? ' y Enter para elegir una' : ''}.`;

  return (
    <figure className={s.figure}>
      <figcaption className={s.head}>
        <span className={s.title}>
          {title} <span className={s.unit}>({unit})</span>
        </span>
        {multi ? (
          <span className={s.legend}>
            {series.map((line) => (
              <span key={line.id} className={s.legendItem}>
                <svg width="18" height="8" aria-hidden="true">
                  <line
                    x1="1"
                    x2="17"
                    y1="4"
                    y2="4"
                    stroke={line.color}
                    strokeWidth="2"
                    strokeDasharray={line.dashed ? '4 3' : undefined}
                    strokeLinecap="round"
                  />
                </svg>
                {line.name}
              </span>
            ))}
          </span>
        ) : readoutIndex !== null ? (
          <span className={s.readout}>
            {fmt(series[0]?.values[readoutIndex], digits)} {unit}
            <span className={s.readoutTime}> · {ticks[readoutIndex]?.time}</span>
          </span>
        ) : null}
      </figcaption>
      <div
        ref={wrapRef}
        className={s.plot}
        tabIndex={0}
        role="img"
        aria-label={description}
        onKeyDown={onKeyDown}
        onBlur={() => {
          setOwner(false);
          onHoverIndex(null);
        }}
      >
        <svg width={width} height={height} className={s.svg} aria-hidden="true">
          <defs>
            <clipPath id={clipId}>
              <rect x={MARGIN.left} y={MARGIN.top - 4} width={plotW} height={plotH + 8} />
            </clipPath>
          </defs>

          {activeIndex !== null && activeIndex >= 0 && activeIndex < n ? (
            <rect
              className={s.activeBand}
              x={x(activeIndex) - plotW / n / 2}
              y={MARGIN.top}
              width={plotW / n}
              height={plotH}
            />
          ) : null}

          {yTicks.map((t) => (
            <g key={t}>
              <line className={s.grid} x1={MARGIN.left} x2={MARGIN.left + plotW} y1={y(t)} y2={y(t)} />
              <text className={s.axisLabel} x={MARGIN.left - 8} y={y(t)} dy="0.32em" textAnchor="end">
                {fmt(t, Math.abs(t) < 10 && !Number.isInteger(t) ? 1 : 0)}
              </text>
            </g>
          ))}

          {refLines.map((ref) =>
            ref.value >= lo && ref.value <= hi ? (
              <g key={ref.label}>
                <line
                  x1={MARGIN.left}
                  x2={MARGIN.left + plotW}
                  y1={y(ref.value)}
                  y2={y(ref.value)}
                  stroke={ref.color}
                  strokeWidth="1.5"
                  strokeDasharray="5 4"
                />
                <text className={s.refLabel} x={MARGIN.left + 4} y={y(ref.value) - 5}>
                  {ref.label}
                </text>
              </g>
            ) : null,
          )}

          <g clipPath={`url(#${clipId})`}>
            {series.map((line, k) => (
              <path
                key={line.id}
                d={paths[k]}
                fill="none"
                stroke={line.color}
                strokeWidth="2"
                strokeLinejoin="round"
                strokeLinecap="round"
                strokeDasharray={line.dashed ? '5 4' : undefined}
              />
            ))}
            {series.map((line) =>
              line.values.map((v, i) =>
                v === null || !Number.isFinite(v) ? null : (
                  <circle
                    key={`${line.id}-${i}`}
                    cx={x(i)}
                    cy={y(v)}
                    r={hoverIndex === i ? 4 : 2.5}
                    fill={line.color}
                    className={s.dot}
                  />
                ),
              ),
            )}
          </g>

          {multi
            ? series.map((line) => {
                const lastIdx = [...line.values].map((v, i) => (v === null ? -1 : i)).filter((i) => i >= 0).pop();
                const last = lastIdx !== undefined ? line.values[lastIdx] : null;
                return last === null || last === undefined || lastIdx === undefined ? null : (
                  <text key={line.id} className={s.endLabel} x={x(lastIdx) + 8} y={y(last)} dy="0.32em">
                    {line.name}
                  </text>
                );
              })
            : null}

          {hoverIndex !== null ? (
            <line
              className={s.crosshair}
              x1={x(hoverIndex)}
              x2={x(hoverIndex)}
              y1={MARGIN.top}
              y2={MARGIN.top + plotH}
            />
          ) : null}

          {showXAxis
            ? ticks.map((tick, i) => (
                <g key={times[i]}>
                  <text
                    className={i === hoverIndex ? s.axisLabelStrong : s.axisLabel}
                    x={x(i)}
                    y={MARGIN.top + plotH + arrowRow + 14}
                    textAnchor="middle"
                  >
                    {plotW / n < 34 ? tick.time.slice(0, 2) : tick.time}
                  </text>
                  {tick.day ? (
                    <text
                      className={s.axisDay}
                      x={x(i)}
                      y={MARGIN.top + plotH + arrowRow + 26}
                      textAnchor="middle"
                    >
                      {tick.day}
                    </text>
                  ) : null}
                </g>
              ))
            : null}

          {directions
            ? directions.map((deg, i) =>
                deg === null ? null : (
                  <g
                    key={`dir-${times[i]}`}
                    transform={`translate(${x(i)},${MARGIN.top + plotH + 11}) rotate(${deg + 180})`}
                  >
                    <path className={s.arrow} d="M0,-6 L0,6 M-3.5,-2 L0,-6 L3.5,-2" />
                  </g>
                ),
              )
            : null}

          <rect
            className={s.hit}
            x={MARGIN.left}
            y={0}
            width={plotW}
            height={MARGIN.top + plotH + arrowRow}
            onPointerMove={onPointerMove}
            onPointerDown={onPointerMove}
            onPointerLeave={() => {
              setOwner(false);
              onHoverIndex(null);
            }}
            onClick={(e) => {
              const svg = e.currentTarget.ownerSVGElement;
              if (svg && onSelectIndex) onSelectIndex(indexAt(e.clientX, svg.getBoundingClientRect()));
            }}
          />
        </svg>

        {owner && hoverIndex !== null && hoverIndex < n ? (
          <div
            className={s.tooltip}
            style={{
              left: flip ? undefined : tooltipLeft + 12,
              right: flip ? width - tooltipLeft + 12 : undefined,
              top: MARGIN.top,
            }}
            aria-hidden="true"
          >
            <div className={s.tooltipTime}>
              {ticks[hoverIndex]?.time} <span className={s.tooltipUtc}>hora local · {ticks[hoverIndex]?.utc}</span>
            </div>
            {series.map((line) => (
              <div key={line.id} className={s.tooltipRow}>
                <span className={s.swatch} style={{ background: line.color }} />
                <span className={s.tooltipName}>{line.name}</span>
                <span className={s.tooltipValue}>
                  {fmt(line.values[hoverIndex], digits)} {unit}
                </span>
              </div>
            ))}
            {directions && directions[hoverIndex] !== null && directions[hoverIndex] !== undefined ? (
              <div className={s.tooltipRow}>
                <span className={s.tooltipName}>Dirección (desde)</span>
                <span className={s.tooltipValue}>{fmt(directions[hoverIndex], 0)}°</span>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </figure>
  );
}

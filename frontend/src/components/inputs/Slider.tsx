import { useId } from 'react';
import s from './Forecast.module.css';

interface Props {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  neutral: number;
  format: (v: number) => string;
  onChange: (v: number) => void;
  disabled?: boolean;
  autoFocus?: boolean;
}

/** Compact range input: label, live value (amber when changed) and double-click to reset. */
export default function Slider({ label, value, min, max, step, neutral, format, onChange, disabled, autoFocus }: Props) {
  const id = useId();
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <div className={s.slider}>
      <div className={s.sliderHead}>
        <label htmlFor={id}>{label}</label>
        <span className={`${s.sliderValue} ${value !== neutral ? s.sliderValueChanged : ''}`}>{format(value)}</span>
      </div>
      <input
        id={id}
        className={s.range}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        data-autofocus={autoFocus ? '' : undefined}
        onChange={(e) => onChange(Number(e.target.value))}
        onDoubleClick={() => onChange(neutral)}
        aria-valuetext={format(value)}
        style={{ ['--fill' as string]: `${fill}%` }}
      />
      <div className={s.sliderScale} aria-hidden="true">
        <span>{format(min)}</span>
        <span>{format(max)}</span>
      </div>
    </div>
  );
}

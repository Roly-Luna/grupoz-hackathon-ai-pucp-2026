/** Left column: the compact "Pronóstico" controls on top, the selected point's charts below. */

import ForecastCard from '../inputs/ForecastCard.tsx';
import PointCard from './PointCard.tsx';
import s from './side.module.css';

export default function LeftColumn() {
  return (
    <div className={s.column}>
      <ForecastCard />
      <PointCard />
    </div>
  );
}

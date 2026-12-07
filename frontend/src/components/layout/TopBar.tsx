import { useAppState } from '../../state/store.ts';
import styles from './Layout.module.css';

function Logo() {
  return (
    <svg className={styles.logo} viewBox="0 0 36 36" aria-hidden="true">
      <defs>
        <linearGradient id="logo-g" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#9fd8ff" />
          <stop offset="1" stopColor="#5ad1e6" />
        </linearGradient>
      </defs>
      <rect width="36" height="36" rx="9" fill="#141e33" stroke="rgba(255,255,255,0.12)" />
      <path d="M4 27 L13 13 L18 20 L23 10 L32 27 Z" fill="url(#logo-g)" opacity="0.92" />
      <path d="M20.6 14 L23 10 L25.6 14.4 L23.6 13.4 L22 15 Z" fill="#f4f6f8" />
    </svg>
  );
}

/** Health dot of GET /health: green = model loaded and DB ok, amber = degraded, red = unreachable. Details in the tooltip. */
function HealthDot() {
  const { health, healthError } = useAppState();
  let tone = '';
  let label = 'Conectando…';
  let detail = 'Comprobando la API del modelo';
  if (healthError) {
    tone = styles.dotBad;
    label = 'API sin conexión';
    detail = healthError;
  } else if (health) {
    const ok = health.status === 'ok' && health.model_loaded && health.database === 'ok';
    tone = ok ? styles.dotOk : styles.dotWarn;
    label = ok ? 'API en línea' : 'API degradada';
    detail = `Modelo ${health.model_loaded ? 'cargado' : 'no cargado'} · base de datos ${health.database === 'ok' ? 'ok' : 'no disponible'}`;
  }
  return (
    <span className={styles.health} role="status" aria-live="polite" title={detail}>
      <span className={`${styles.dot} ${tone}`} aria-hidden="true" />
      {label}
      <span className="visually-hidden">. {detail}</span>
    </span>
  );
}

export default function TopBar() {
  return (
    <header className={styles.topbar}>
      <div className={styles.topbarInner}>
        <div className={styles.brand}>
          <Logo />
          <span className={styles.brandName}>
            Andes <span>3 km</span>
          </span>
          <span className={styles.tagline}>Del GFS de 27 km a mapas de 3 km en segundos</span>
        </div>
        <HealthDot />
      </div>
    </header>
  );
}

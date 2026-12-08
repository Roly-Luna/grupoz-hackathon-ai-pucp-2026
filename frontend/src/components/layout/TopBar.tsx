import { useAppState } from '../../state/store.ts';
import styles from './Layout.module.css';

function Logo() {
  return (
    <svg className={styles.logo} viewBox="0 0 40 40" aria-hidden="true">
      <rect x="1" y="1" width="38" height="38" rx="10" fill="#122039" stroke="rgba(106,174,255,0.45)" />
      {/* El Inti detrás de dos nevados */}
      <circle cx="26.5" cy="14" r="4.6" fill="#f2c14e" />
      <path d="M4 32 L14 15 L20 23.5 L25 17 L36 32 Z" fill="#6aaeff" />
      <path d="M14 15 L17 20 L15.2 19.3 L13.8 20.8 L12.3 19 L11.2 20 Z" fill="#eef3fb" />
      <path d="M25 17 L27.6 20.4 L26 19.8 L24.8 21 L23.4 19.8 Z" fill="#eef3fb" />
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
          <div className={styles.brandText}>
            <span className={styles.brandName}>
              Andes <span>3 km</span>
            </span>
            <span className={styles.brandSub}>Cordillera Blanca · Callejón de Huaylas</span>
          </div>
          <span className={styles.tagline}>La helada de esta noche, en tu parcela · del GFS de 27 km a 3 km con IA</span>
        </div>
        <span className={styles.chip} title="Dominio del modelo: 70 × 35 píxeles de 3 km, de 115 m a 5782 m">
          Áncash · Perú
        </span>
        <HealthDot />
      </div>
    </header>
  );
}

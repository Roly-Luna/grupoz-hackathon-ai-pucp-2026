import CenterStage from './components/center/CenterStage.tsx';
import ChatPanel from './components/chat/ChatPanel.tsx';
import styles from './components/layout/Layout.module.css';
import TopBar from './components/layout/TopBar.tsx';
import LeftColumn from './components/side/LeftColumn.tsx';
import { AssetsProvider } from './state/assets.tsx';
import { useBootstrap } from './state/bootstrap.ts';
import { StoreProvider } from './state/store.ts';

function Shell() {
  useBootstrap();
  return (
    <div className={styles.app}>
      <a className="visually-hidden" href="#main">Saltar al contenido</a>
      <TopBar />
      <main id="main" className={styles.main}>
        <aside className={styles.left} aria-label="Pronóstico y punto">
          <LeftColumn />
        </aside>
        <div className={styles.center}>
          <CenterStage />
        </div>
        <div className={styles.right}>
          <ChatPanel />
        </div>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <StoreProvider>
      <AssetsProvider>
        <Shell />
      </AssetsProvider>
    </StoreProvider>
  );
}

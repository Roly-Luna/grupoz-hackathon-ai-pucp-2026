import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";
import { MapContainer, Marker, Popup, TileLayer, useMap } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Activity, AlertTriangle, Bot, ChevronDown, Clock3, Cloud, CloudSun,
  Droplets, Globe2, Home, Layers3, Map as MapIcon, MapPin, Menu, Moon,
  Mountain, Play, Search, Send, ShieldCheck, Sun, Thermometer, Wind, X,
} from "lucide-react";
import { api, type Prediction } from "./api";
import { useStore } from "./store";

type View = "home" | "map" | "forecast" | "alerts" | "assistant";
type Language = "es" | "qu";
const navItems = [
  { id: "home" as const, es: "Inicio", qu: "Qallariy", icon: Home },
  { id: "map" as const, es: "Mapa interactivo", qu: "Kawsay pacha mapa", icon: MapIcon },
  { id: "forecast" as const, es: "Pronóstico", qu: "Pacha willakuy", icon: CloudSun },
  { id: "alerts" as const, es: "Alertas", qu: "Yuyaychaykuna", icon: AlertTriangle },
  { id: "assistant" as const, es: "Asistente IA", qu: "Yachay yanapaq", icon: Bot },
];
const copy = {
  es: {
    greeting: "Hola, explora el clima de Áncash",
    subtitle: "Pronósticos de alta resolución (3 km) con inteligencia artificial",
    search: "Buscar lugar, distrito o coordenadas",
    temperature: "Temperatura", humidity: "Humedad relativa", wind: "Viento",
    risk: "Nivel de riesgo", summary: "Resumen", forecast: "Pronóstico",
    risks: "Riesgos", recommendations: "Recomendaciones", map: "Mapa",
    terrain: "Relieve", forecast24: "Pronóstico meteorológico",
    activeAlerts: "Alertas activas", assistant: "Asistente IA",
    ask: "Pregunta sobre el clima, riesgos o recomendaciones.",
    askNow: "Preguntar ahora", modelOnline: "Modelo conectado",
    modelOffline: "Modelo desconectado", noData: "Sin datos consultados",
    runForecast: "Ejecutar pronóstico", send: "Enviar",
    placeholder: "Escribe tu consulta…", responding: "Respondiendo",
    mapTitle: "Cordillera Blanca", mapSubtitle: "Explora localidades y relieve",
    topo: "Mapa topográfico", streets: "Mapa de calles",
  },
  qu: {
    greeting: "Allinlla, Áncashpa pachanta qhaway",
    subtitle: "3 km chiqaplla pacha willakuy, inteligencia artificialwan",
    search: "Llaqta utaq coordenadasta maskay",
    temperature: "Ruphay", humidity: "Yakuyay", wind: "Wayra",
    risk: "Kaqlla", summary: "Pisiyachisqa", forecast: "Pacha willakuy",
    risks: "Kaqkuna", recommendations: "Yuyaychaykuna", map: "Mapa",
    terrain: "Pacha sayay", forecast24: "Pacha willakuy",
    activeAlerts: "Kaq willakuykuna", assistant: "Yachay yanapaq",
    ask: "Pachamanta tapuykunata ruray.",
    askNow: "Tapuy kunan", modelOnline: "Modelo tinkisqa",
    modelOffline: "Modelo mana tinkisqa", noData: "Manaraq willakuy kanchu",
    runForecast: "Pacha willakuyta ruray", send: "Kachay",
    placeholder: "Tapuykita qillqay…", responding: "Kutichichkan",
    mapTitle: "Cordillera Blanca", mapSubtitle: "Llaqtakunata pacha sayayta qhaway",
    topo: "Pacha sayay mapa", streets: "Callikuna mapa",
  },
};
const celsius = (value: number) => (value - 273.15).toFixed(1);
const windSpeed = (p: Prediction) => (Math.hypot(p.U, p.V) * 3.6).toFixed(1);
const markerIcon = L.divIcon({
  className: "andes-marker",
  html: '<span class="andes-marker-core"></span>',
  iconSize: [22, 22],
  iconAnchor: [11, 11],
});

export default function App() {
  const [view, setView] = useState<View>("home");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [language, setLanguage] = useState<Language>("es");
  const [place, setPlace] = useState("Huaraz");
  const [date, setDate] = useState("");
  const [hour, setHour] = useState("12");
  const [row, setRow] = useState("35");
  const [col, setCol] = useState("17");
  const [message, setMessage] = useState("");
  const [streaming, setStreaming] = useState<{ content: string; createdAt: string } | null>(null);
  const [streamIndex, setStreamIndex] = useState(0);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const { theme, toggleTheme, thread, messages, addMessage } = useStore();
  const t = copy[language];

  const model = useQuery({ queryKey: ["model"], queryFn: api.modelInfo, retry: false });
  const modelHealth = useQuery({ queryKey: ["model-health"], queryFn: api.modelHealth, refetchInterval: 30000, retry: false });
  const agentHealth = useQuery({ queryKey: ["agent-health"], queryFn: api.agentHealth, refetchInterval: 30000, retry: false });
  const [latest, setLatest] = useState<Prediction | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  useEffect(() => {
    if (model.data?.available_from) setDate(model.data.available_from.slice(0, 10));
    if (model.data?.evaluation_hours_utc?.length) setHour(String(model.data.evaluation_hours_utc[0]));
  }, [model.data]);

  useEffect(() => {
    if (!streaming) return;
    if (streamIndex >= streaming.content.length) {
      addMessage({ role: "assistant", content: streaming.content, createdAt: streaming.createdAt });
      setStreaming(null);
      setStreamIndex(0);
      return;
    }
    const timer = window.setTimeout(() => {
      setStreamIndex((index) => Math.min(index + 3, streaming.content.length));
    }, 13);
    return () => window.clearTimeout(timer);
  }, [streaming, streamIndex, addMessage]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, streamIndex]);

  const prediction = useMutation({
    mutationFn: () => {
      if (!date) throw new Error("Selecciona una fecha disponible.");
      if (Number(row) < 0 || Number(row) > 69 || Number(col) < 0 || Number(col) > 34) {
        throw new Error("La celda debe estar dentro de la grilla WRF (70 × 35).");
      }
      const validTime = new Date(date + "T" + hour.padStart(2, "0") + ":00:00Z").toISOString();
      return api.predict([validTime], Number(row), Number(col));
    },
    onSuccess: (result) => setLatest(result.predictions[0] ?? null),
  });

  const chat = useMutation({
    mutationFn: (text: string) => api.chat(thread, text),
    onSuccess: (result) => {
      setStreaming({ content: result.answer, createdAt: result.created_at });
      setStreamIndex(0);
    },
  });

  function sendMessage(event: FormEvent) {
    event.preventDefault();
    const value = message.trim();
    if (!value || chat.isPending || streaming) return;
    addMessage({ role: "user", content: value, createdAt: new Date().toISOString() });
    setMessage("");
    chat.mutate(value);
  }

  function handleComposerKey(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  const modelOnline = modelHealth.data?.status === "ok";
  const agentOnline = agentHealth.data?.status === "ok";
  const title = navItems.find((item) => item.id === view)?.[language] ?? t.greeting;

  return (
    <div className="app-shell">
      <aside className={"sidebar " + (mobileOpen ? "sidebar-open" : "")}>
        <a className="brand-lockup" href="#" onClick={(event) => { event.preventDefault(); setView("home"); }}>
          <AndesLogo />
          <span><strong>Andes</strong><b>Intelligence</b></span>
          <button className="mobile-close icon-button" onClick={(event) => { event.preventDefault(); setMobileOpen(false); }} aria-label="Cerrar menú"><X size={18} /></button>
        </a>
        <p className="brand-description">Clima y riesgos en la Cordillera Blanca</p>
        <div className="nav-label">PLATAFORMA</div>
        <nav className="side-nav" aria-label="Navegación principal">
          {navItems.map(({ id, icon: Icon }) => (
            <button key={id} className={"nav-item " + (view === id ? "active" : "")} onClick={() => { setView(id); setMobileOpen(false); }}>
              <Icon size={19} /><span>{navItems.find((item) => item.id === id)?.[language]}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-spacer" />
        <div className="region-mini"><span>ÁREA DE ESTUDIO</span><strong>Cordillera Blanca</strong><small>Áncash · Perú</small><div className="region-spark"><i /><i /><i /><i /><i /><i /></div></div>
        <a className="repo-anchor" href="https://github.com/Roly-Luna/grupoz-hackathon-ai-pucp-2026" target="_blank" rel="noreferrer"><Activity size={15} /> Proyecto de investigación</a>
        <small className="sidebar-foot">GRUPOZ · HACKATHON IA PUCP 2026</small>
      </aside>
      {mobileOpen && <button className="mobile-scrim" onClick={() => setMobileOpen(false)} aria-label="Cerrar menú" />}

      <main className="main-area">
        <header className="topbar">
          <button className="mobile-menu icon-button" onClick={() => setMobileOpen(true)} aria-label="Abrir menú"><Menu /></button>
          <div className="breadcrumbs"><span>Andes Intelligence</span><i>/</i><b>{title}</b></div>
          <div className="topbar-actions">
            <span className={"service-pill " + (modelOnline ? "is-online" : "")}><i />{modelOnline ? t.modelOnline : t.modelOffline}</span>
            <label className="language-select" aria-label="Seleccionar idioma"><Globe2 size={16} /><select value={language} onChange={(event) => setLanguage(event.target.value as Language)}><option value="es">Español</option><option value="qu">Runasimi (Quechua)</option></select><ChevronDown size={14} /></label>
            <button className="icon-button theme-toggle" onClick={toggleTheme} aria-label={theme === "dark" ? "Activar tema claro" : "Activar tema oscuro"} title={theme === "dark" ? "Tema claro" : "Tema oscuro"}>{theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}</button>
          </div>
        </header>

        <div className="page-content">
          {view === "home" && (
            <div className="dashboard-stack">
              <div className="welcome-row">
                <div><span className="eyebrow">CENTRO DE MONITOREO METEOROLÓGICO</span><h1>{t.greeting}</h1><p>{t.subtitle}</p></div>
                <label className="place-search"><Search size={18} /><input aria-label={t.search} value={place} onChange={(event) => setPlace(event.target.value)} placeholder={t.search} /></label>
              </div>
              <section className="metric-grid">
                {[
                  { label: t.temperature, value: latest ? celsius(latest.T) : "—", unit: "°C", icon: Thermometer, note: latest ? "Última inferencia" : t.noData },
                  { label: t.humidity, value: latest ? latest.RH.toFixed(0) : "—", unit: "%", icon: Droplets, note: "Humedad estimada" },
                  { label: t.wind, value: latest ? windSpeed(latest) : "—", unit: "km/h", icon: Wind, note: "Velocidad estimada" },
                  { label: "Estado del modelo", value: modelOnline ? "En línea" : "Sin conexión", unit: "", icon: ShieldCheck, note: model.isLoading ? "Consultando servicio" : "API de inferencia" },
                ].map(({ label, value, unit, icon: Icon, note }) => (
                  <article className="metric-card" key={label}><span className="metric-icon"><Icon size={22} /></span><div><span>{label}</span><strong>{value}<small> {unit}</small></strong><small className="metric-note">{note}</small></div></article>
                ))}
              </section>
              <section className="main-grid">
                <MapPreview place={place} onClick={() => setView("map")} />
                <aside className="panel location-card">
                  <div className="location-head"><MapPin size={25} /><div><h2>{place || "Huaraz"}</h2><p>Áncash · 3,052 m s. n. m.</p></div><span className="location-fav"><Mountain size={20} /></span></div>
                  <div className="location-tabs"><b>{t.summary}</b><button onClick={() => setView("forecast")}>{t.forecast}</button><button onClick={() => setView("alerts")}>{t.risks}</button><button onClick={() => setView("alerts")}>{t.recommendations}</button></div>
                  <div className="weather-summary"><CloudSun size={43} /><div><strong>{latest ? celsius(latest.T) + " °C" : "—"}</strong><small>{latest ? "Última predicción del modelo" : t.noData}</small></div></div>
                  <div className="location-facts"><span><Droplets /> {t.humidity}: {latest ? latest.RH.toFixed(0) + " %" : "—"}</span><span><Wind /> {t.wind}: {latest ? windSpeed(latest) + " km/h" : "—"}</span><span><Clock3 /> {latest ? "Última consulta" : "Esperando consulta"}</span></div>
                  <div className="info-callout"><b>¿Qué significa?</b><p>Los valores aparecen después de ejecutar una inferencia real. No se muestran observaciones inventadas.</p></div>
                </aside>
              </section>
              <section className="lower-grid">
                <article className="panel teaser"><span className="eyebrow">INFERENCIA</span><h2>{t.forecast24}</h2><p>Consulta temperatura, humedad y viento para una celda WRF y una hora disponible.</p><button className="btn btn-primary" onClick={() => setView("forecast")}>{t.runForecast} <Play size={15} /></button></article>
                <article className="panel service-panel"><span className="eyebrow">PLATAFORMA</span><h2>Estado de servicios</h2><Service name="Model API" ok={modelOnline} /><Service name="Agent API" ok={agentOnline} /><Service name="Supabase" ok={modelOnline && agentOnline} /></article>
                <article className="assistant-teaser"><span className="assistant-icon"><Bot size={24} /></span><span className="eyebrow">{t.assistant}</span><h2>Comprende el clima de los Andes</h2><p>{t.ask}</p><button className="btn btn-light" onClick={() => setView("assistant")}>{t.askNow} <Send size={15} /></button></article>
              </section>
              <div className="model-footnote"><Layers3 size={17} /><span><b>{model.data?.name ?? "JADNet Blend"}</b> · {model.data?.version ?? "Versión no disponible"} · Grilla {model.data?.grid.rows ?? 70} × {model.data?.grid.cols ?? 35} · RH, T, U, V</span></div>
            </div>
          )}

          {view === "map" && <div className="dashboard-stack"><PageHeading eyebrow="EXPLORACIÓN GEOGRÁFICA" title={t.mapTitle} subtitle={t.mapSubtitle} /><InteractiveMap place={place} setPlace={setPlace} language={language} theme={theme} /></div>}

          {view === "forecast" && (
            <div className="dashboard-stack">
              <PageHeading eyebrow="MOTOR DE INFERENCIA" title={t.forecast} subtitle="Genera una predicción para una fecha, hora UTC y celda WRF." />
              <div className="forecast-layout">
                <section className="panel query-panel"><span className="eyebrow">PARÁMETROS</span><h2>Configurar consulta</h2>
                  <label className="field-label">Fecha disponible (UTC)<input type="date" value={date} min={model.data?.available_from.slice(0, 10)} max={model.data?.available_to.slice(0, 10)} onChange={(event) => setDate(event.target.value)} /></label>
                  <label className="field-label">Hora de evaluación<select value={hour} onChange={(event) => setHour(event.target.value)}>{(model.data?.evaluation_hours_utc ?? [0, 3, 6, 9, 12, 15, 18, 21]).map((value) => <option key={value} value={String(value)}>{String(value).padStart(2, "0")}:00 UTC</option>)}</select></label>
                  <div className="coordinate-fields"><label className="field-label">Fila (0–69)<input type="number" min="0" max="69" value={row} onChange={(event) => setRow(event.target.value)} /></label><label className="field-label">Columna (0–34)<input type="number" min="0" max="34" value={col} onChange={(event) => setCol(event.target.value)} /></label></div>
                  <p className="field-hint">Grilla WRF: 70 × 35. Fila 0 = sur; columna 0 = oeste.</p>
                  <button className="btn btn-primary btn-wide" disabled={prediction.isPending || !date || Number(row) < 0 || Number(row) > 69 || Number(col) < 0 || Number(col) > 34} onClick={() => prediction.mutate()}>{prediction.isPending ? "Calculando…" : t.runForecast}</button>
                  {prediction.isError && <p className="inline-error" role="alert">{prediction.error.message}</p>}{prediction.isSuccess && <p className="inline-success" role="status">Predicción generada correctamente.</p>}
                </section>
                <section className="panel result-panel"><span className="eyebrow">SALIDA DEL MODELO</span><h2>Resultado de inferencia</h2>{latest ? <div className="result-values"><Result label={t.temperature} value={celsius(latest.T)} unit="°C" /><Result label={t.humidity} value={latest.RH.toFixed(2)} unit="%" /><Result label="Viento U" value={latest.U.toFixed(2)} unit="m/s" /><Result label="Viento V" value={latest.V.toFixed(2)} unit="m/s" /><small>Celda {latest.row}, {latest.col} · {new Date(latest.valid_time).toLocaleString("es-PE", { timeZone: "UTC" })} UTC</small></div> : <EmptyState icon={<Cloud size={34} />} title="Esperando una predicción" description="Ejecuta una consulta para visualizar los valores calculados por JADNet + Ridge." />}</section>
              </div>
            </div>
          )}

          {view === "alerts" && <div className="dashboard-stack"><PageHeading eyebrow="CENTRO DE PREVENCIÓN" title={t.risks} subtitle="Estado de los datos y límites de interpretación de las predicciones." /><div className="alerts-grid"><article className="panel alert-card"><AlertTriangle /><div><span className="eyebrow">ESTADO DE DATOS</span><h2>{modelOnline ? "Modelo disponible" : "Modelo sin conexión"}</h2><p>{modelOnline ? "La API responde. Ejecuta una predicción para evaluar condiciones." : "No se puede consultar el modelo en este momento."}</p></div></article><article className="panel alert-card"><ShieldCheck /><div><span className="eyebrow">RIESGO METEOROLÓGICO</span><h2>{latest ? "Evaluación pendiente" : "Sin evaluación"}</h2><p>No se muestran niveles de peligro sin umbrales oficiales validados.</p></div></article></div><div className="panel safety-note"><b>Importante</b><p>Esta herramienta experimental no reemplaza alertas oficiales de SENAMHI, INDECI ni autoridades locales.</p></div></div>}

          {view === "assistant" && (
            <div className="dashboard-stack assistant-layout">
              <PageHeading eyebrow="ASISTENCIA METEOROLÓGICA" title={t.assistant} subtitle="Consulta el pronóstico, comprende riesgos y explora las variables del modelo." />
              <section className="panel chat-panel">
                <header className="chat-header"><span className="chat-avatar"><Bot size={22} /></span><div><b>Andes Intelligence</b><small><i className={agentOnline ? "online-dot" : ""} />{agentOnline ? "Asistente conectado" : "Asistente sin conexión"}</small></div><span className="chat-model-label">IA METEOROLÓGICA</span></header>
                <div className="chat-body" aria-live="polite">
                  {messages.length === 0 && !chat.isPending && <div className="chat-welcome"><span className="chat-welcome-icon"><Bot size={30} /></span><h2>¿Qué deseas consultar?</h2><p>Pregunta sobre el pronóstico, las variables meteorológicas o el funcionamiento del modelo.</p><div className="suggestions"><button type="button" onClick={() => setMessage("¿Qué variables meteorológicas predice el modelo?")}>¿Qué variables predice el modelo?</button><button type="button" onClick={() => setMessage("¿Cómo interpreto la temperatura y la humedad?")}>¿Cómo interpreto la temperatura y la humedad?</button><button type="button" onClick={() => setMessage("¿Qué significa el downscaling GFS a WRF?")}>¿Qué es el downscaling GFS → WRF?</button></div></div>}
                  {messages.map((item, index) => <ChatMessage key={item.createdAt + index} role={item.role} content={item.content} />)}
                  {chat.isPending && <div className="chat-message assistant"><small>ANDES AI</small><div className="typing-bubble"><span /><span /><span /></div><p className="typing-label">{t.responding}…</p></div>}
                  {streaming && <div className="chat-message assistant"><small>ANDES AI</small><p>{streaming.content.slice(0, streamIndex)}<span className="stream-cursor" /></p></div>}
                  <div ref={chatEndRef} />
                </div>
                <form className="chat-composer" onSubmit={sendMessage}>
                  <textarea value={message} onChange={(event) => setMessage(event.target.value)} onKeyDown={handleComposerKey} placeholder={t.placeholder} rows={2} maxLength={4000} aria-label={t.placeholder} />
                  <div className="composer-actions"><small>Enter para enviar · Shift + Enter para nueva línea</small><button className="btn btn-primary" type="submit" disabled={!message.trim() || chat.isPending || !!streaming || !agentOnline}><Send size={16} /> {t.send}</button></div>
                </form>
                {chat.isError && <p className="inline-error chat-error" role="alert">No se pudo obtener una respuesta. Verifica que Agent API esté operativo e inténtalo nuevamente.</p>}
              </section>
            </div>
          )}
        </div>
        <footer className="page-footer"><span>ANDES INTELLIGENCE</span><span>Downscaling meteorológico · GFS → WRF</span><span>GRUPOZ · PUCP 2026</span></footer>
      </main>
    </div>
  );
}

function AndesLogo() {
  return <svg className="andes-logo" viewBox="0 0 72 54" role="img" aria-label="Logotipo Andes Intelligence"><path d="M4 43 23 16l10 13L44 7l24 36H4Z" fill="none" stroke="currentColor" strokeWidth="4.2" strokeLinejoin="round" /><path d="m15 43 17-18 8 10 6-8 15 16M36 43l8-11 8 11" fill="none" stroke="currentColor" strokeWidth="3.2" strokeLinejoin="round" /><path d="m41 7 3 9 8 1-8 3-3 8-3-8-8-3 8-1 3-9Z" fill="currentColor" opacity=".9" /></svg>;
}

function PageHeading({ eyebrow, title, subtitle }: { eyebrow: string; title: string; subtitle: string }) {
  return <div className="page-heading"><span className="eyebrow">{eyebrow}</span><h1>{title}</h1><p>{subtitle}</p></div>;
}
function Service({ name, ok }: { name: string; ok: boolean }) {
  return <div className="service-row"><i className={ok ? "dot ok" : "dot"} /><b>{name}</b><small>{ok ? "Operativo" : "Sin conexión"}</small></div>;
}
function Result({ label, value, unit }: { label: string; value: string; unit: string }) {
  return <div className="result-value"><span>{label}</span><b>{value}<small> {unit}</small></b></div>;
}
function EmptyState({ icon, title, description }: { icon: ReactNode; title: string; description: string }) {
  return <div className="empty-state">{icon}<b>{title}</b><p>{description}</p></div>;
}
function ChatMessage({ role, content }: { role: "user" | "assistant"; content: string }) {
  return <article className={"chat-message " + role}><small>{role === "user" ? "TÚ" : "ANDES AI"}</small><p>{content}</p></article>;
}
function MapPreview({ place, onClick }: { place: string; onClick: () => void }) {
  return <button className="map-preview" onClick={onClick} aria-label="Abrir mapa interactivo">
    <div className="map-preview-art"><div className="preview-map-label"><MapPin size={17} />{place || "Huaraz"}</div><span className="preview-mountain mountain-one" /><span className="preview-mountain mountain-two" /><span className="preview-mountain mountain-three" /><span className="preview-summit">NEVADO HUASCARÁN</span><span className="preview-city city-one">Huaraz</span><span className="preview-city city-two">Caraz</span><span className="preview-city city-three">Yungay</span></div>
    <div className="map-preview-footer"><span><MapPin size={15} /> Cordillera Blanca · Áncash</span><b>Explorar mapa <span>↗</span></b></div>
  </button>;
}
function FlyToLocation({ lat, lng }: { lat: number; lng: number }) {\n  const map = useMap();\n  useEffect(() => { map.flyTo([lat, lng], Math.max(map.getZoom(), 9), { duration: 0.8 }); }, [map, lat, lng]);\n  return null;\n}\nfunction MapResizeHandler() {
  const map = useMap();
  useEffect(() => { const timer = window.setTimeout(() => map.invalidateSize(), 100); return () => window.clearTimeout(timer); }, [map]);
  return null;
}
function InteractiveMap({ place, setPlace, language, theme }: { place: string; setPlace: (value: string) => void; language: Language; theme: "light" | "dark" }) {
  const [layer, setLayer] = useState<"street" | "topo">("topo");
  const cities = [
    { name: "Huaraz", position: [-9.5278, -77.5278] as [number, number], elevation: "3,052 m s. n. m." },
    { name: "Caraz", position: [-9.0467, -77.8114] as [number, number], elevation: "2,256 m s. n. m." },
    { name: "Yungay", position: [-9.1383, -77.7439] as [number, number], elevation: "2,458 m s. n. m." },
    { name: "Nevado Huascarán", position: [-9.1219, -77.6044] as [number, number], elevation: "6,768 m s. n. m." },
  ];
  const selected = cities.find((city) => city.name.toLowerCase() === place.toLowerCase()) ?? cities[0];
  const tileUrl = theme === "dark"\n    ? "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"\n    : layer === "topo"\n      ? "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png"\n      : "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
  return <div className="interactive-map-layout">
    <section className="map-panel">
      <div className="map-toolbar"><div className="map-layer-switch"><button className={layer === "street" ? "selected" : ""} onClick={() => setLayer("street")}><MapIcon size={15} /> {copy[language].streets}</button><button className={layer === "topo" ? "selected" : ""} onClick={() => setLayer("topo")}><Mountain size={15} /> {copy[language].topo}</button></div><span className="map-live-label"><i /> CARTOGRAFÍA EN VIVO</span></div>
      <MapContainer center={selected.position} zoom={9} scrollWheelZoom className="leaflet-map">
        <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' url={tileUrl} />
        <MapResizeHandler />\n        <FlyToLocation lat={selected.position[0]} lng={selected.position[1]} />
        {cities.map((city) => <Marker key={city.name} position={city.position} icon={markerIcon} eventHandlers={{ click: () => setPlace(city.name) }}><Popup><b>{city.name}</b><br />{city.elevation}</Popup></Marker>)}
      </MapContainer>
      <div className="map-attribution-note">Mapa © OpenStreetMap · Relieve © OpenTopoMap · Selecciona un marcador para ver la localidad</div>
    </section>
    <aside className="panel map-info-panel">
      <span className="eyebrow">PUNTOS DE INTERÉS</span><h2>Cordillera Blanca</h2><p>Selecciona una localidad para centrar el mapa y consultar su ubicación.</p>
      <label className="field-label">Buscar localidad<input value={place} onChange={(event) => setPlace(event.target.value)} placeholder="Huaraz, Caraz, Yungay…" /></label>
      <div className="map-city-list">{cities.map((city) => <button key={city.name} className={"map-city-item " + (selected.name === city.name ? "selected" : "")} onClick={() => setPlace(city.name)}><span className="city-pin"><MapPin size={17} /></span><span><b>{city.name}</b><small>{city.elevation}</small></span><span className="city-arrow">↗</span></button>)}</div>
      <div className="map-legend"><span><i className="legend-blue" /> Localidad</span><span><i className="legend-snow" /> Cumbre</span></div>
      <p className="map-disclaimer">La capa topográfica muestra relieve cartográfico, no un modelo 3D de terreno. Las predicciones del modelo se consultan en la sección Pronóstico.</p>
    </aside>
  </div>;
}

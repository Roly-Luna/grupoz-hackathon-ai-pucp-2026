import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Activity,
  ArrowDownToLine,
  ArrowUpRight,
  Bot,
  Check,
  ChevronDown,
  Cloud,
  Command,
  Cpu,
  Database,
  Gauge,
  Github,
  Layers3,
  LoaderCircle,
  MapPin,
  Moon,
  Play,
  Send,
  Sun,
  Wind,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type ModelInfo, type Prediction } from "./api";
import { useStore } from "./store";

const navigation = [
  { id: "overview" as const, label: "Resumen", icon: Activity },
  { id: "forecast" as const, label: "Prediccion", icon: Cloud },
  { id: "assistant" as const, label: "Asistente IA", icon: Bot },
];

export default function App() {
  const { view, setView, theme, toggleTheme } = useStore();
  const model = useQuery({
    queryKey: ["model"],
    queryFn: api.modelInfo,
    retry: false,
  });
  const modelHealth = useQuery({
    queryKey: ["model-health"],
    queryFn: api.modelHealth,
    refetchInterval: 30000,
  });
  const agentHealth = useQuery({
    queryKey: ["agent-health"],
    queryFn: api.agentHealth,
    refetchInterval: 30000,
  });
  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);
  const connected =
    modelHealth.data?.status === "ok" && agentHealth.data?.status === "ok";
  return (
    <div className="app">
      <aside className="sidebar">
        <button className="brand" onClick={() => setView("overview")}>
          <span className="brand-icon">
            <Wind size={21} />
          </span>
          <span>
            <b>ANDES</b>
            <small>INTELLIGENCE</small>
          </span>
        </button>
        <p className="nav-caption">PLATAFORMA</p>
        <nav>
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setView(id)}
              className={"nav-link " + (view === id ? "selected" : "")}
            >
              <Icon size={18} />
              <span>{label}</span>
              {view === id && <i />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="region-card">
            <span>ZONA DE ESTUDIO</span>
            <b>Cordillera Blanca</b>
            <small>Ancash, Peru · Andes</small>
            <div className="region-bars">
              <i />
              <i />
              <i />
              <i />
              <i />
            </div>
          </div>
          <a
            className="repo-link"
            href="https://github.com/Roly-Luna/grupoz-hackathon-ai-pucp-2026"
            target="_blank"
            rel="noreferrer"
          >
            <Github size={15} />
            Repositorio del proyecto
          </a>
          <small className="sidebar-foot">
            GRUPOZ · HACKATHON IA PUCP 2026
          </small>
        </div>
      </aside>
      <main className="main">
        <header className="topbar">
          <div className="mobile-brand">
            <span className="brand-icon">
              <Wind size={18} />
            </span>
            <b>ANDES INTELLIGENCE</b>
          </div>
          <div className="crumb">
            Workspace <span>/</span>{" "}
            <b>{navigation.find((x) => x.id === view)?.label}</b>
          </div>
          <div className="top-actions">
            <span className={"connection " + (connected ? "online" : "")}>
              <i />
              {connected ? "Servicios conectados" : "Servicios sin conexion"}
            </span>
            <button
              className="theme-btn"
              onClick={toggleTheme}
              aria-label="Cambiar tema"
            >
              {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <span className="avatar">GZ</span>
          </div>
        </header>
        <div className="content">
          {view === "overview" && (
            <Overview
              model={model.data}
              modelError={model.isError}
              modelLoading={model.isLoading}
              modelHealth={modelHealth.data?.status === "ok"}
              agentHealth={agentHealth.data?.status === "ok"}
            />
          )}
          {view === "forecast" && <Forecast model={model.data} />}
          {view === "assistant" && <Assistant />}
        </div>
        <footer className="footer">
          <span>
            <Command size={13} /> ANDES INTELLIGENCE
          </span>
          <span>Downscaling meteorologico · GFS → WRF</span>
          <span>v1.0.0</span>
        </footer>
      </main>
    </div>
  );
}
function PageTitle({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="page-title">
      <div>
        <div className="eyebrow">
          <i />
          {eyebrow}
        </div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}
function Section({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="section-heading">
      <div>
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
    </div>
  );
}
function Service({
  name,
  description,
  ok,
  icon: Icon,
}: {
  name: string;
  description: string;
  ok: boolean;
  icon: typeof Cpu;
}) {
  return (
    <div className="service">
      <span className="service-icon">
        <Icon size={18} />
      </span>
      <span className="service-copy">
        <b>{name}</b>
        <small>{description}</small>
      </span>
      <span className={"service-state " + (ok ? "" : "offline")}>
        <i />
        {ok ? "Operativo" : "Sin conexion"}
      </span>
    </div>
  );
}
function Overview({
  model,
  modelError,
  modelLoading,
  modelHealth,
  agentHealth,
}: {
  model?: ModelInfo;
  modelError: boolean;
  modelLoading: boolean;
  modelHealth: boolean;
  agentHealth: boolean;
}) {
  const latest = useStore((s) => s.latest);
  const setView = useStore((s) => s.setView);
  const point = latest?.predictions[0];
  return (
    <div className="stack">
      <PageTitle
        eyebrow="CENTRO DE MONITOREO METEOROLOGICO"
        title="Inteligencia para los Andes."
        description="Explora predicciones de alta resolucion para la Cordillera Blanca."
        action={
          <button className="btn primary" onClick={() => setView("forecast")}>
            Nueva prediccion <ArrowUpRight size={15} />
          </button>
        }
      />
      <section className="hero">
        <div className="hero-copy">
          <span className="hero-tag">
            <i />
            MODELO DE DOWNSCALING
          </span>
          <h2>
            Del pronostico global
            <br />
            <em>a la escala local.</em>
          </h2>
          <p>
            Transformamos datos meteorologicos GFS en estimaciones de mayor
            resolucion sobre el terreno complejo de los Andes peruanos.
          </p>
          <div className="hero-stats">
            <div>
              <b>
                {model?.grid.rows || 70} × {model?.grid.cols || 35}
              </b>
              <small>GRILLA WRF</small>
            </div>
            <div>
              <b>4</b>
              <small>VARIABLES</small>
            </div>
            <div>
              <b>~3 km</b>
              <small>RESOLUCION</small>
            </div>
          </div>
        </div>
        <div className="mountains" aria-hidden="true">
          <div className="orbit one" />
          <div className="orbit two" />
          <div className="peak p1" />
          <div className="peak p2" />
          <div className="peak p3" />
          <div className="peak p4" />
          <span>9°32′S · 77°32′W</span>
        </div>
      </section>
      <Section
        title="Estado de la plataforma"
        description="Disponibilidad de los servicios y del modelo de inferencia."
      />
      <div className="service-grid">
        <Service
          name="API del modelo"
          description="Inferencia JADNet + Ridge"
          ok={modelHealth}
          icon={Cpu}
        />
        <Service
          name="Agente IA"
          description="Asistente meteorologico"
          ok={agentHealth}
          icon={Bot}
        />
        <Service
          name="Base de datos"
          description="Persistencia de resultados"
          ok={modelHealth && agentHealth}
          icon={Database}
        />
      </div>
      <Section
        title="Modelo activo"
        description="Metadatos reportados por la API de inferencia."
      />
      <section className="model-card">
        <span className="model-icon">
          <Layers3 size={21} />
        </span>
        <div className="model-main">
          <b>{model?.name || "JADNet Blend"}</b>
          <small>
            {model?.description ||
              (modelLoading
                ? "Consultando metadatos..."
                : modelError
                  ? "No se pudo conectar con la API del modelo."
                  : "Modelo meteorologico")}
          </small>
        </div>
        <div className="model-data">
          <span>VERSION</span>
          <b>{model?.version || "—"}</b>
        </div>
        <div className="model-data">
          <span>VARIABLES</span>
          <b>RH · T · U · V</b>
        </div>
        <div className="model-data">
          <span>HORAS UTC</span>
          <b>
            {model?.evaluation_hours_utc
              ?.map((h) => String(h).padStart(2, "0"))
              .join(" · ") || "00 · 03 · ... · 21"}
          </b>
        </div>
      </section>
      {modelError && (
        <p className="notice">
          La API del modelo no responde. Inicia los servicios y actualiza la
          pagina.
        </p>
      )}
      <Section
        title="Ultimo resultado"
        description={
          latest
            ? "Ultima prediccion generada en esta sesion."
            : "Ejecuta una prediccion para consultar variables atmosfericas."
        }
      />
      {point ? (
        <div className="metrics">
          <Metric
            icon={Gauge}
            label="HUMEDAD RELATIVA"
            value={point.RH.toFixed(1)}
            unit="%"
          />
          <Metric
            icon={Cloud}
            label="TEMPERATURA"
            value={(point.T - 273.15).toFixed(1)}
            unit="°C"
          />
          <Metric
            icon={Wind}
            label="VIENTO"
            value={Math.hypot(point.U, point.V).toFixed(1)}
            unit="m/s"
          />
          <Metric
            icon={Check}
            label="PUNTOS"
            value={String(latest.count)}
            unit="celdas"
          />
        </div>
      ) : (
        <div className="empty">
          <Activity size={22} />
          <div>
            <b>Aun no hay predicciones</b>
            <small>
              Genera un resultado para visualizar las variables atmosfericas.
            </small>
          </div>
          <button className="btn secondary" onClick={() => setView("forecast")}>
            Ir a prediccion <ArrowUpRight size={14} />
          </button>
        </div>
      )}
    </div>
  );
}
function Metric({
  icon: Icon,
  label,
  value,
  unit,
}: {
  icon: typeof Gauge;
  label: string;
  value: string;
  unit: string;
}) {
  return (
    <div className="metric">
      <span>
        <small>{label}</small>
        <Icon size={16} />
      </span>
      <b>
        {value}
        <i>{unit}</i>
      </b>
      <small>Valor de la celda consultada</small>
    </div>
  );
}

function Forecast({ model }: { model?: ModelInfo }) {
  const latest = useStore((s) => s.latest);
  const setLatest = useStore((s) => s.setLatest);
  const [date, setDate] = useState("");
  const [hour, setHour] = useState("all");
  const [row, setRow] = useState("35");
  const [col, setCol] = useState("17");
  const mutation = useMutation({
    mutationFn: () =>
      api.predict(
        (hour === "all" ? hours : [Number(hour)]).map((h) =>
          new Date(
            date + "T" + String(h).padStart(2, "0") + ":00:00Z",
          ).toISOString(),
        ),
        Number(row),
        Number(col),
      ),
    onSuccess: setLatest,
  });
  const hours = model?.evaluation_hours_utc || [0, 3, 6, 9, 12, 15, 18, 21];
  useEffect(() => {
    if (model?.available_from) setDate(model.available_from.slice(0, 10));
  }, [model?.available_from]);
  const download = () => {
    if (!latest) return;
    const keys = ["id", "valid_time", "row", "col", "RH", "T", "U", "V"];
    const rows = [
      keys.join(","),
      ...latest.predictions.map((p) =>
        keys.map((k) => String(p[k as keyof Prediction])).join(","),
      ),
    ];
    const url = URL.createObjectURL(
      new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download =
      "andes-prediccion-" + latest.prediction_id.slice(0, 8) + ".csv";
    a.click();
    URL.revokeObjectURL(url);
  };
  return (
    <div className="stack">
      <PageTitle
        eyebrow="MOTOR DE INFERENCIA"
        title="Prediccion local."
        description="Consulta las variables meteorologicas estimadas sobre la grilla WRF."
      />
      <div className="forecast-layout">
        <section className="panel form-panel">
          <div className="panel-title">
            <span className="panel-icon">
              <MapPin size={17} />
            </span>
            <div>
              <b>Configurar consulta</b>
              <small>Fecha, horas UTC y celda de grilla.</small>
            </div>
          </div>
          <label>
            FECHA DE PRONOSTICO (UTC)
            <input
              type="date"
              value={date}
              min={model?.available_from.slice(0, 10)}
              max={model?.available_to.slice(0, 10)}
              onChange={(e) => setDate(e.target.value)}
            />
          </label>
          <label>
            HORA DE PRONOSTICO
            <div className="select-box">
              <select value={hour} onChange={(e) => setHour(e.target.value)}>
                <option value="all">Todas las horas disponibles</option>
                {hours.map((h) => (
                  <option key={h} value={String(h)}>
                    {String(h).padStart(2, "0")}:00 UTC
                  </option>
                ))}
              </select>
              <ChevronDown size={15} />
            </div>
          </label>
          <div className="form-separator" />
          <div className="grid-label">
            <b>CELDA DE LA GRILLA WRF</b>
            <span>70 × 35</span>
          </div>
          <div className="coord-grid">
            <label>
              FILA
              <input
                type="number"
                min="0"
                max="69"
                value={row}
                onChange={(e) => setRow(e.target.value)}
              />
            </label>
            <label>
              COLUMNA
              <input
                type="number"
                min="0"
                max="34"
                value={col}
                onChange={(e) => setCol(e.target.value)}
              />
            </label>
          </div>
          <small className="field-note">Fila 0 = sur · Columna 0 = oeste</small>
          <button
            className="btn primary full"
            disabled={
              mutation.isPending ||
              !date ||
              Number(row) < 0 ||
              Number(row) > 69 ||
              Number(col) < 0 ||
              Number(col) > 34
            }
            onClick={() => mutation.mutate()}
          >
            {mutation.isPending ? (
              <LoaderCircle className="spin" size={16} />
            ) : (
              <Play size={15} />
            )}
            {mutation.isPending ? "Calculando..." : "Ejecutar prediccion"}
          </button>
          {mutation.isError && (
            <p className="error" role="alert">
              {mutation.error.message}. Verifica la fecha y los artefactos del
              modelo.
            </p>
          )}
          {mutation.isSuccess && (
            <p className="success">
              Prediccion generada y guardada correctamente.
            </p>
          )}
          <small className="field-note">
            Resultado generado por la API real del modelo.
          </small>
        </section>
        <section className="panel result-panel">
          <div className="result-head">
            <div>
              <b>Resultado de inferencia</b>
              <small>
                {latest
                  ? "ID: " + latest.prediction_id
                  : "Los resultados apareceran aqui al ejecutar una consulta."}
              </small>
            </div>
            {latest && (
              <button className="btn secondary small" onClick={download}>
                <ArrowDownToLine size={14} />
                Exportar CSV
              </button>
            )}
          </div>
          {latest ? (
            <>
              <div className="result-meta">
                <div>
                  <small>MODELO</small>
                  <b>{latest.model.name}</b>
                </div>
                <div>
                  <small>VERSION</small>
                  <b>{latest.model.version}</b>
                </div>
                <div>
                  <small>PUNTOS</small>
                  <b>{latest.count}</b>
                </div>
              </div>
              <ForecastChart predictions={latest.predictions} />
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>HORA UTC</th>
                      <th>CELDA</th>
                      <th>RH (%)</th>
                      <th>T (K)</th>
                      <th>U (m/s)</th>
                      <th>V (m/s)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {latest.predictions.slice(0, 8).map((p) => (
                      <tr key={p.id}>
                        <td>
                          {new Date(p.valid_time).toLocaleString("es-PE", {
                            dateStyle: "medium",
                            timeStyle: "short",
                            timeZone: "UTC",
                          })}
                        </td>
                        <td>
                          {p.row}, {p.col}
                        </td>
                        <td>{p.RH.toFixed(2)}</td>
                        <td>{p.T.toFixed(2)}</td>
                        <td>{p.U.toFixed(2)}</td>
                        <td>{p.V.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="result-empty">
              <Activity size={26} />
              <b>Esperando una prediccion</b>
              <small>
                Configura una consulta para obtener RH, temperatura y
                componentes del viento.
              </small>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
function ForecastChart({ predictions }: { predictions: Prediction[] }) {
  const data = predictions.map((p) => ({
    time: new Date(p.valid_time).toLocaleTimeString("es-PE", {
      hour: "2-digit",
      minute: "2-digit",
      timeZone: "UTC",
    }),
    RH: p.RH,
    Temperatura: p.T - 273.15,
    Viento: Math.hypot(p.U, p.V),
  }));
  return (
    <div className="chart">
      <div className="chart-heading">
        <div>
          <b>Variables atmosfericas</b>
          <small>Valores del punto consultado</small>
        </div>
        <span>
          <i /> RH <i className="orange" /> T <i className="blue" /> Viento
        </span>
      </div>
      <div className="chart-area">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={data}
            margin={{ top: 10, right: 8, left: -20, bottom: 0 }}
          >
            <CartesianGrid
              stroke="var(--line)"
              strokeDasharray="4 5"
              vertical={false}
            />
            <XAxis
              dataKey="time"
              tick={{ fill: "var(--muted)", fontSize: 10 }}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              tick={{ fill: "var(--muted)", fontSize: 10 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              contentStyle={{
                background: "var(--surface)",
                border: "1px solid var(--border)",
                borderRadius: 10,
                color: "var(--text)",
                fontSize: 11,
              }}
            />
            <Line
              type="monotone"
              dataKey="RH"
              stroke="#18a69a"
              strokeWidth={2.5}
              dot={{ r: 3 }}
            />
            <Line
              type="monotone"
              dataKey="Temperatura"
              stroke="#e9a04d"
              strokeWidth={2.5}
              dot={{ r: 3 }}
            />
            <Line
              type="monotone"
              dataKey="Viento"
              stroke="#7188d9"
              strokeWidth={2.5}
              dot={{ r: 3 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
function Assistant() {
  const { messages, addMessage, thread } = useStore();
  const [input, setInput] = useState("");
  const mutation = useMutation({
    mutationFn: (text: string) => api.chat(thread, text),
    onSuccess: (data) =>
      addMessage({
        role: "assistant",
        content: data.answer,
        createdAt: data.created_at,
      }),
    onError: (error) =>
      addMessage({
        role: "assistant",
        content: "No pude completar la consulta: " + error.message,
        createdAt: new Date().toISOString(),
      }),
  });
  const suggestions = [
    "¿Que variables predice el modelo?",
    "Explicame la resolucion de la grilla WRF.",
    "¿Como interpreto la humedad relativa?",
  ];
  const sendText = (value: string) => {
    const text = value.trim();
    if (!text || mutation.isPending) return;
    addMessage({
      role: "user",
      content: text,
      createdAt: new Date().toISOString(),
    });
    setInput("");
    mutation.mutate(text);
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    sendText(input);
  };
  return (
    <div className="stack assistant-page">
      <PageTitle
        eyebrow="ASISTENTE METEOROLOGICO"
        title="Conversa con los datos."
        description="Consulta el modelo y comprende sus variables con ayuda de IA."
      />
      <section className="chat-panel">
        <header>
          <span className="chat-icon">
            <Bot size={20} />
          </span>
          <div>
            <b>Andes Assistant</b>
            <small>
              <i /> Agente conversacional meteorologico
            </small>
          </div>
          <span className="chat-tag">GRUPOZ AI</span>
        </header>
        <div className="chat-messages">
          {messages.length === 0 ? (
            <div className="chat-welcome">
              <span>
                <Bot size={24} />
              </span>
              <h2>¿Que deseas explorar hoy?</h2>
              <p>
                Puedo ayudarte a interpretar las variables del modelo, consultar
                predicciones y explicar el proceso de downscaling.
              </p>
              <div>
                {suggestions.map((s) => (
                  <button key={s} onClick={() => setInput(s)}>
                    {s}
                    <ArrowUpRight size={13} />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m, i) => (
              <div className={"message " + m.role} key={m.createdAt + i}>
                <span>{m.role === "user" ? "TU" : "ANDES AI"}</span>
                <p>{m.content}</p>
              </div>
            ))
          )}
          {mutation.isPending && (
            <div className="message assistant">
              <span>ANDES AI</span>
              <p>
                <LoaderCircle className="spin" size={15} /> Procesando
                consulta...
              </p>
            </div>
          )}
        </div>
        <form className="composer" onSubmit={submit}>
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Escribe tu consulta sobre el clima o el modelo..."
            rows={2}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                e.currentTarget.form?.requestSubmit();
              }
            }}
          />
          <button
            className="send"
            type="submit"
            disabled={!input.trim() || mutation.isPending}
            aria-label="Enviar"
          >
            <Send size={17} />
          </button>
          <small>Enter para enviar · Shift + Enter para nueva linea</small>
        </form>
      </section>
      <p className="disclaimer">
        <Bot size={14} /> Las respuestas se generan con el agente IA conectado
        al backend. Verifica los datos importantes con las fuentes
        correspondientes.
      </p>
    </div>
  );
}

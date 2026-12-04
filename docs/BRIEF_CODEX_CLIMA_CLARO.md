# Brief de producto e implementación para Codex — Clima Claro

> Instrucción para implementar mejoras directamente en la rama actual. No crear otra rama, PR ni despliegue.

## 1. Misión y producto

Convierte la aplicación existente en **Clima Claro**, una herramienta comprensible para explorar microclimas históricos de la Cordillera Blanca y ayudar a equipos agrícolas y técnicos a decidir **dónde conviene observar, comparar o hacer una medición local**.

La app usa estimaciones históricas de un modelo de downscaling sobre una grilla de 70 × 35 celdas (~3 km); no es pronóstico en tiempo real, alerta oficial ni recomendación agronómica. Su valor es hacer visible la variación espacial, permitir inspeccionar celdas y comunicar hallazgos con contexto, límites y fuente.

- **Nombre:** Clima Claro
- **Descriptor:** Explorador de microclima andino
- **Frase:** “Entiende cómo cambia el clima en la Cordillera, celda por celda.”

Usa español en toda la interfaz, informes, errores, documentación de usuario y ejemplos visibles. No incluyas palabras, selector ni traducciones en quechua. Conserva la paleta verde y crea un logotipo vectorial original, sencillo y legible. No uses marcas de terceros.

## 2. Reglas de trabajo

1. Inspecciona la rama actual, el estado del árbol de trabajo, instrucciones locales (AGENTS.md y similares), endpoints y esquema real de datos. No presupongas que README está actualizado: la rama usa HTML/CSS/JavaScript modular, Canvas y WebGL, aunque documentos antiguos mencionen React.
2. Trabaja en la rama donde se encuentra el usuario. No cambies de rama, no abras PR, no publiques ni despliegues.
3. Conserva inferencia del modelo, grilla 2D, terreno 3D con DEM si existe, selección, chat, persistencia y PDF.
4. No inventes mediciones, coordenadas, altitud, incertidumbre, alertas, beneficios de cosecha ni precisión no demostrada. Si falta un dato/servicio, presenta estado vacío claro y una acción recuperable.
5. No cambies el modelo, su conjunto de evaluación ni sus predicciones para incorporar APIs externas. Esas fuentes son solo contexto comparativo.
6. Antes de sumar dependencias, servicios o imágenes Docker, demuestra la necesidad. Prioriza herramientas existentes. No pidas credenciales que no se necesitan.

## 3. Público, problema y valor agregado

**Usuarios iniciales:** personal de extensión agrícola, asesores técnicos, investigadores y organizaciones locales que necesitan entender diferencias de clima y relieve entre sectores antes de planificar observaciones de campo.

**Problema:** un resultado de modelo por sí solo es difícil de interpretar. Una tabla o imagen de colores no explica qué variable se ve, qué significa una celda, si el dato es histórico ni qué habría que comprobar en terreno.

**Valor agregado de Clima Claro:**

- Explorar temperatura, humedad relativa y viento en la grilla real; seleccionar una celda y relacionar sus valores con ubicación/elevación solo si esos metadatos están disponibles.
- Comparar patrones, rangos y periodos históricos con leyendas, unidades, orientación y explicaciones sencillas.
- Superponer el campo estimado al relieve real en 3D si el DEM está disponible; enlazar la celda entre 2D, 3D, tarjetas, chat e informe.
- Convertir una exploración en informe legible que explica qué se observó y qué podría merecer una visita o medición local.
- Ofrecer asistente que explica datos y metodología sin convertir estimaciones históricas en instrucciones de riego, pronósticos ni alertas.

**Límite visible:** una celda de ~3 km no identifica una parcela ni reemplaza sensores, estaciones, conocimiento local o asesoría agronómica. No prometer que el modelo por sí solo mejora cosechas o decisiones de cultivo. Validar beneficio requiere trabajo con agricultores y técnicos, mediciones locales y datos de cultivos, suelos y calendario fenológico.

## 4. Dirección visual e interacción

### Tipografía e identidad

- Actualiza título, metadatos, nombre, encabezado, PDF, nombres de archivo y ayuda a **Clima Claro**.
- Diseña logotipo SVG original relacionado con montaña, clima y lectura de datos. Debe funcionar en favicon, encabezado e informe.
- Crea jerarquía tipográfica premium: títulos con personalidad, texto cómodo, números tabulares para métricas y monospace solo para IDs. Prefiere una familia variable con fallback local. Si se usa Google Fonts, añade fallback robusto; el producto no debe depender de esa red.
- Refina la paleta verde existente con fondos neutros y colores científicos consistentes. Verifica contraste; el color no es el único medio para identificar variable o estado.
- Evita aspecto de plantilla; no sacrifiques legibilidad por decoración.

### Grilla nítida y zoom

“4K” significa nitidez en pantallas HiDPI y exportación grande, no reservar siempre un canvas 4K que degrade el rendimiento.

- Escala Canvas por devicePixelRatio manteniendo dimensiones CSS, proporción y selección correcta. Limita factor en vivo por memoria/rendimiento.
- Añade controles visibles de zoom +/−/restablecer y desplazamiento con mouse/trackpad y gestos táctiles. El zoom con rueda se centra en el puntero y tiene límites. Incluye “Ver toda la grilla” e indicador del nivel.
- Corrige hit testing y selección bajo zoom/desplazamiento. Mantén teclado, toque y alternativa accesible a los gestos. No deshabilites el zoom de página.
- Exporta PNG de alta resolución mediante render fuera de pantalla (objetivo 3840 px de ancho si proporción/memoria lo permiten), con leyenda y orientación, sin coste innecesario en el canvas interactivo.
- Mantén leyenda, orientación y controles fuera de la zona de datos. En móvil, no tapes la interacción 3D.

### Animación climática con propósito

- Añade capa opcional de partículas/flechas de viento derivada de U y V; calcula bien velocidad y dirección.
- Incluye controles activar/pausar/apagar, leyenda, velocidad y unidades.
- No animes lluvia, nieve, nubes, sol ni alertas: no son variables del modelo disponible. No interpoles periodos/celdas dando apariencia de observaciones nuevas.
- Respeta prefers-reduced-motion, pausa con pestaña oculta, limita cuadros y ofrece representación estática equivalente.
- Transiciones breves y discretas, sin parpadeos o movimiento continuo innecesario.

### Vistas 2D y 3D

- 2D: variable, unidad, UTC y hora peruana cuando corresponda, escala/leyenda, orientación, resolución y carácter histórico.
- 3D: usa el DEM real de la API actual. Explica qué representa color y altura. No sustituyas DEM por forma inventada sin identificarla.
- Enlaza selección, coordenadas, elevación y valor en ambas vistas. Si faltan DEM/coordenadas, desactiva solo lo dependiente y explica.
- Sin WebGL, ofrece fallback 2D funcional y mensaje claro; nunca superficie negra vacía.
- Muestra atribución y resolución de capas externas. No conviertas la grilla en mapa de parcelas/límites no disponibles.

## 5. PDF e imagen

Rediseña la exportación actual y comprueba el PDF renderizado página por página.

El PDF debe:

1. Tener fuente normal, espaciado, márgenes y saltos de página legibles; tablas sin cortes ni desbordamientos.
2. Identificar Clima Claro, fecha de generación, periodo, variables/unidades, versión del modelo y tamaño/resolución.
3. Incluir grilla 2D nítida, vista 3D representativa si DEM/WebGL disponibles y celda activa. Si no se puede exportar 3D, generar una imagen compatible o explicar el motivo; nunca sustituirla con datos falsos.
4. Separar estadísticas del área y lectura de celda; incluir mínimo/media/máximo solo del alcance consultado.
5. Explicar qué patrón se observa y qué lugar/periodo podría ameritar verificación, rastreando interpretación a valores incluidos. No presentar consejos de cultivo como hechos.
6. Incluir metodología, fuente, límites, resolución, carácter histórico/no operativo y licencias/atribuciones externas.
7. Usar tablas, títulos y leyendas. Evitar líneas largas, tracking excesivo y tipografía ornamental en cuerpo. Texto seleccionable cuando la herramienta lo permita.
8. Usar nombre descriptivo, por ejemplo clima-claro-informe-2024-07-02-1200utc.pdf.

El botón Informe PDF debe ser visible y accesible. La exportación PNG se presenta como acción distinta.

## 6. API externa gratuita

### Recomendación: Open-Meteo Historical Weather API

Evalúa esta API como **contexto independiente** para variables históricas (p. ej. precipitación, temperatura, humedad, evapotranspiración o suelo según disponibilidad) con ERA5-Land. Su reanálisis ERA5-Land es 0.1° (~9 km), ERA5 0.25° (~25 km): más gruesos que los ~3 km de la grilla del producto. No etiquetar esos valores como celdas de 3 km ni mezclarlos en la predicción. La API gratuita es solo para uso no comercial, con atribución CC BY 4.0, límite de llamadas y sin garantía de disponibilidad. Confirma que el uso de la competencia/proyecto satisface los términos vigentes antes de activarla.

Fuentes oficiales a revisar:
- [Documentación Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Términos de Open-Meteo](https://open-meteo.com/en/terms)
- [Licencia y atribución](https://open-meteo.com/en/license)

NASA POWER es otra fuente oficial gratuita para meteorología/radiación, pero su malla global en productos diarios (~0.5°) es demasiado gruesa para describir microclimas locales. No añadirla solo por el nombre NASA. [Documentación NASA POWER](https://power.larc.nasa.gov/docs/services/api/).

Si se integra:
- Panel separado “Contexto externo”; nunca colorear la grilla con esta información ni presentarla como observación local/modelo de 3 km.
- Mostrar producto/reanálisis, periodo, resolución, unidad, zona horaria, fecha de consulta, atribución y nota de que no equivale a medición de campo.
- Consultar pocas ubicaciones representativas, no hacer 2,450 llamadas. Limitar parámetros, cachear en backend, añadir timeout, límites y error recuperable.
- La app debe funcionar si el servicio no está disponible.
- No exponer secretos en JS. La opción no necesita clave: no añadas una clave inventada a .env. Si se habilita, variables opcionales no secretas en .env.example:
  ```env
  EXTERNAL_CONTEXT_ENABLED=false
  OPEN_METEO_BASE_URL=https://archive-api.open-meteo.com/v1/archive
  OPEN_METEO_TIMEOUT_SECONDS=8
  OPEN_METEO_CACHE_TTL_SECONDS=86400
  ```
- No habilitar por defecto hasta confirmar compatibilidad del uso no comercial y que se quiere incluir. Documentar cómo desactivar.

**Primero mejora la app con los datos disponibles.** No bloquees el trabajo esperando API o credenciales.

## 7. Experiencia de análisis

- Flujo guiado: elegir fecha/hora válida → ejecutar o recuperar estimación → explorar variable → inspeccionar celda → leer contexto → guardar/exportar.
- Estados de carga, éxito, error, datos parciales y servicio caído con texto comprensible y acción recuperable.
- Mostrar UTC y conversión peruana sin ambigüedad.
- Explicar unidades; no dejar Kelvin, U/V o IDs técnicos como única lectura.
- Diferenciar estadística de área, valores de celda y contexto externo.
- Permitir reconocer/recuperar consultas guardadas con fecha, hora, variable y celda usando persistencia existente. Antes de modificar DB, verificar rutas de listado/lectura; migraciones reversibles si hacen falta.
- Chat en español: respuesta breve primero, detalle a pedido; indicar variable/periodo. Conservar contrato de herramientas, SSE y persistencia. Ocultar trazas, nombres/argumentos internos, razonamiento privado y errores crudos.
- Si el backend calcula la respuesta completa antes de fragmentar SSE, no llamarlo generación en vivo. Cambiar a streaming real solo si se conserva compatibilidad del cliente.

## 8. Modularización senior

La rama usa HTML/CSS/JS modular sin necesidad evidente de framework. **No migres a React/TypeScript ni agregues bundler por moda.**

Reduce frontend/index.html a shell semántico y carga de módulos. Extrae responsabilidades reales de la vista monolítica; no crees archivos innecesarios. Dirección posible:

```text
frontend/
├── index.html
├── css/
│   ├── tokens.css
│   ├── base.css
│   ├── layout.css
│   └── components.css
└── js/
    ├── app.js
    ├── api/client.js
    ├── api/climate-service.js
    ├── state/exploration-state.js
    ├── components/controls.js
    ├── components/map-toolbar.js
    ├── components/chat-panel.js
    ├── components/report.js
    ├── visualizations/climate-grid.js
    ├── visualizations/terrain-3d.js
    ├── visualizations/wind-particles.js
    └── utils/{units,dates,accessibility}.js
```

Ajusta a la estructura actual y extrae solo límites de responsabilidad reales. Evita estado global implícito, listeners duplicados, funciones gigantes y selectores DOM no validados. Mantén separación entre presentación, estado, API y cálculos puros; no introduzcas framework sin razón concreta.

En backend, revisa servicios/tablas antes de tocar. Mantén secretos solo en servidor, validación de entradas, consultas parametrizadas, errores estables y logs sin credenciales. API externa, si se integra, va en cliente de backend aislado con timeout/cache; no crear microservicio salvo necesidad demostrada. Actualiza Compose solo si el cambio requiere imagen, paquete o variable.

## 9. Usabilidad y heurísticas

Aplica las 10 heurísticas de Nielsen y verifica WCAG 2.2 AA como marcos relacionados pero distintos:

1. Estado del sistema: carga, guardado, dibujo, consulta y exportación con resultado claro.
2. Correspondencia con mundo real: términos simples, orientación, hora local/UTC, unidades y leyenda.
3. Control/libertad: cancelar o deshacer cuando proceda, restablecer vista/zoom, nueva consulta sin perder informe.
4. Consistencia: nombres, colores, formatos y significados compartidos entre app, chat y PDF.
5. Prevención de errores: validar fechas/horas/índices; evitar doble envío o pérdida accidental.
6. Reconocer antes que recordar: selección, periodo y filtros visibles; ayuda y leyenda al alcance.
7. Flexibilidad/eficiencia: atajos y acciones recientes sin ocultar ayuda.
8. Diseño minimalista: priorizar el análisis, mantener contexto esencial y ocultar detalles técnicos secundarios.
9. Recuperación de errores: decir qué falló, qué se conservó y cómo continuar.
10. Ayuda/documentación: glosario, límites, fuente, versión y ayuda contextual accionable.

Además: teclado completo, foco visible, contraste, landmarks semánticos, labels, lector de pantalla, aria-live moderado, no depender del color, controles táctiles adecuados, reflow/zoom al 200 %, alternativa a gestos, reduced motion y fallback sin WebGL. No uses color/animación para riesgo no predicho.

Documenta hallazgos de revisión heurística con pantalla/flujo, problema, severidad, cambio y pendiente; no declares cumplida una heurística sin evidencia de verificación.

## 10. Datos y confianza

- Verifica metadata de API antes de codificar límites; el conjunto de evaluación descrito cubre 2024-07-02 a 2024-08-04 y las horas indicadas por la competencia.
- Mantén etiqueta “Exploración histórica”. No sugerir monitoreo actual.
- Diferencia resolución (~3 km), tamaño de grilla y precisión. Una celda no es finca ni estación.
- No afirmar beneficios productivos no medidos. Documenta cómo validar en campo: entrevistas, zonas de medición, comparación con sensores/estaciones, error por altitud/estación y decisiones tomadas.
- Respeta la licencia del dataset; no empaquetes ni redistribuyas datos de evaluación/entrenamiento no autorizados en artefactos, PDFs públicos o descargas.

## 11. Entregables

1. Nombre Clima Claro, español integral, SVG propio y sistema visual verde refinado.
2. Grilla 2D HiDPI, zoom accesible, hit-testing correcto y exportación PNG grande.
3. Viento opcional U/V con pausa/apagado y alternativa estática.
4. 3D y fallback útiles, enlazados con la misma celda/variable.
5. PDF profesional comprobado visualmente.
6. Frontend modular y documentación corregida para coincidir con el código.
7. Revisión backend y arreglos solo para brechas reales.
8. API histórica externa opcional, separada y atribuida solo si términos son compatibles; no necesita clave.
9. Docker/.env.example coherentes, sin contenedores innecesarios.

## 12. Aceptación

- En menos de un minuto se entiende qué es, para quién es y qué no concluye.
- Toda la experiencia/PDF en español, sin SALLQA ni quechua residual.
- Grilla nítida con redimensionado/HiDPI; zoom, selección y reset funcionan en escritorio y móvil.
- PNG realmente grande, con leyenda/orientación/variable.
- Viento fiel a U/V; pause/off/reduced motion; no sugiere lluvia o alertas inventadas.
- 3D con DEM cuando exista y fallback explicativo; sin panel negro.
- PDF legible al 100 %, imprimible y copiable, sin desbordes ni sustituciones falsas, con 2D y 3D si están disponibles.
- Predicciones salen del modelo actual; datos externos claramente separados y atribuidos.
- API, persistencia, exportación y carga con recuperación clara; sin trazas o secretos visibles.
- Revisar flujo principal, móvil, teclado, lector de pantalla, contraste, reduced motion y navegador sin WebGL.
- Compose válido y README, .env.example, endpoints y heurísticas coincidentes con código.
- Resumen final en español: cambios, módulos, fuentes/licencias, verificaciones, límites y configuración manual necesaria.

## 13. Orden de ejecución

1. Inspeccionar rama, instrucciones, estado, app/backend, Docker, esquemas, endpoints, PDF y documentación; anotar contradicciones.
2. Presentar plan corto y continuar sin pausar por decisiones rutinarias.
3. Priorizar grilla/zoom, identidad en español, 3D y PDF.
4. Modularizar con límites simples.
5. Evaluar API externa, mantener apagada por defecto y verificar términos.
6. Actualizar documentación/configuración/Docker solo para cambios reales.
7. Ejecutar verificaciones relevantes y revisar visualmente vistas/PDF; corregir fallos.
8. Resumir. No crear rama ni PR.

---

## Prompt para iniciar a Codex

Implementa este brief completo en la rama activa. Inspecciona el repositorio y sus instrucciones, contrasta código con documentación y presenta un plan corto; después ejecuta los cambios sin detenerte por decisiones rutinarias. Conserva el modelo, los datos y contratos existentes; no inventes resultados; usa español integral; no cambies de rama, no abras PR ni despliegues. Prioriza Clima Claro, grilla HiDPI con zoom/PNG grande, viento U/V accesible, 3D con fallback, PDF profesional y modularización sensata. API externa solo como contexto histórico separado, gratuito/no comercial y atribuido tras confirmar términos; no necesita clave, no la solicites. Mantén Docker/configuración sincronizados con cambios reales. Cumple criterios de aceptación y comunica límites o pasos que requieren intervención humana.

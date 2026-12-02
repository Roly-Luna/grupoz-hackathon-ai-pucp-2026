# Evaluación UX — 10 heurísticas de Nielsen

Aplicación: Andes Intelligence  
Interfaz: dashboard meteorológico de la Cordillera Blanca.

1. **Visibilidad del estado del sistema.** Los indicadores de Model API y Agent API muestran conexión o desconexión; las consultas muestran estados de cálculo, éxito y error.
2. **Correspondencia entre el sistema y el mundo real.** Se emplean términos meteorológicos conocidos, unidades físicas, horas UTC, localidades de Áncash y referencias a la grilla WRF.
3. **Control y libertad del usuario.** La navegación permite cambiar entre Inicio, Mapa, Pronóstico, Alertas y Asistente; el menú móvil puede cerrarse.
4. **Consistencia y estándares.** Navegación, tarjetas, botones, formularios, iconografía y colores mantienen patrones comunes en todas las vistas.
5. **Prevención de errores.** Los campos de fila y columna limitan la grilla WRF (0–69 y 0–34); la consulta se deshabilita si faltan datos o hay valores fuera de rango.
6. **Reconocimiento antes que recuerdo.** Se muestran etiquetas, unidades, límites de la grilla y horas UTC junto a los controles.
7. **Flexibilidad y eficiencia de uso.** Se ofrecen accesos directos desde el dashboard al pronóstico y al asistente, además de preguntas sugeridas.
8. **Diseño estético y minimalista.** La jerarquía visual prioriza indicadores, mapa, resumen y acciones; los detalles técnicos secundarios quedan agrupados.
9. **Ayuda para reconocer, diagnosticar y recuperarse de errores.** Los estados de error y desconexión indican qué servicio no responde y cuándo una consulta no se pudo completar.
10. **Ayuda y documentación.** La interfaz identifica el modelo, variables, grilla y propósito del sistema. El panel de alertas aclara que la herramienta es experimental y no reemplaza avisos oficiales.

## Consideraciones de integridad de datos

- Los valores meteorológicos solo se muestran cuando proceden de una respuesta real de la API de predicción.
- La vista de relieve incluida en esta iteración es esquemática; no representa un mapa GIS georreferenciado.
- No se generan niveles de riesgo oficiales ni recomendaciones de seguridad sin umbrales validados y fuentes autorizadas.
- El tema claro/oscuro utiliza el estado persistente existente de Zustand.
- El diseño adapta navegación, tarjetas, formularios y paneles a pantallas móviles mediante CSS responsive.

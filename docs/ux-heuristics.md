# Evaluación UX: 10 heurísticas de Nielsen

Producto: Andes Intelligence  
Contexto: dashboard de consulta meteorológica para la Cordillera Blanca, Áncash.

## Aplicación de las heurísticas

1. **Visibilidad del estado del sistema.** El dashboard diferencia el estado del Model API y Agent API. Las consultas muestran carga, éxito y error. El asistente presenta una animación de tres puntos mientras espera la respuesta y revela el texto progresivamente después de recibirlo.
2. **Correspondencia entre el sistema y el mundo real.** La interfaz utiliza términos meteorológicos comprensibles, unidades físicas, horas UTC, localidades conocidas de Áncash y referencias explícitas a la grilla WRF.
3. **Control y libertad del usuario.** La interfaz permite alternar el tema, elegir una variable, cambiar entre las vistas 2D y 3D, ajustar la fecha y hora y seleccionar una celda de la grilla.
4. **Consistencia y estándares.** Se mantiene un sistema común de tipografía Inter, espaciado, botones, estados, iconografía y tarjetas. Los controles cartográficos siguen patrones habituales de mapas web.
5. **Prevención de errores.** La consulta valida la fecha, la fila (0–69) y la columna (0–34); el botón se deshabilita cuando faltan datos o los valores exceden la grilla. Enter envía el mensaje y Shift+Enter inserta una nueva línea.
6. **Reconocimiento antes que recuerdo.** Las etiquetas de los formularios muestran unidades, límites, localidad seleccionada, atribución cartográfica y estado de servicios. Las preguntas sugeridas ayudan a iniciar el chat.
7. **Flexibilidad y eficiencia de uso.** Se puede explorar la malla completa o una celda, alternar variables y enviar mensajes con teclado o botón. Toda la interfaz está en español.
8. **Diseño estético y minimalista.** La jerarquía prioriza indicadores, mapa, resumen y acciones principales. Se ofrece tema claro y oscuro de alto contraste, con fondo casi negro en modo oscuro.
9. **Ayuda para reconocer, diagnosticar y recuperarse de errores.** Los mensajes de error explican el problema de la consulta y los indicadores permiten distinguir servicios disponibles y no disponibles. Se aclara cuándo no hay datos.
10. **Ayuda y documentación.** Se identifican el modelo, las variables, la resolución de la grilla y el origen cartográfico. La sección de alertas advierte que el prototipo no reemplaza las fuentes oficiales.

## Decisiones de integridad y alcance

- Las variables meteorológicas solo se muestran cuando proceden de una respuesta de la API de predicción.
- El mapa usa teselas cartográficas de OpenStreetMap y OpenTopoMap; en tema oscuro usa una capa oscura de CARTO.
- Los marcadores de Huaraz, Caraz, Yungay y el nevado Huascarán son ubicaciones cartográficas de referencia.
- La capa topográfica es un mapa raster de relieve, no una escena 3D con edificios o vegetación.
- El texto del asistente se revela progresivamente en la interfaz una vez recibida la respuesta completa del endpoint actual. No se afirma que el backend transmita tokens en streaming.
- El asistente usa un emblema propio de montaña y estrella, y se identifica en la interfaz como “Asistente SALLQA”.
- El informe de exploración incluye la grilla 2D y la vista 3D disponible, con una aclaración si la altura representa la variable y no el relieve real.
- No se calculan niveles de riesgo oficiales ni recomendaciones de seguridad sin umbrales validados y fuentes autorizadas.

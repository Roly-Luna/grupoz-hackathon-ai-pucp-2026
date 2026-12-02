# GrupoZ — Hackathon IA PUCP 2026

Proyecto de downscaling meteorologico para la Cordillera Blanca. El modelo transforma variables GFS de baja resolucion en estimaciones de mayor resolucion para RH, T, U y V.

## Estructura

```text
backend/                 Servicios de API (se implementaran despues)
frontend/                Interfaz web
docker/                  Orquestacion de contenedores
training/                Experimentos, analisis, pruebas y artefactos
configs/                 Configuracion de JADNet
jadnet/                  Paquete Python del modelo
modal_app/               Entrenamiento e inferencia en Modal
scripts/                 Utilidades del proyecto
docs/                    Documentacion tecnica y del reto
```

Los directorios de analisis, experimentos, notebooks y pruebas se encuentran en `training/`. Los paquetes `jadnet/` y `modal_app/` se mantienen temporalmente en la raiz para conservar los imports y comandos actuales de Python y Modal. No se ha cambiado la logica del modelo ni los archivos de entrenamiento.

## Entorno

Se utiliza `uv` con `pyproject.toml` y `uv.lock` en la raiz del repositorio:

```bash
uv sync
uv run pytest training/tests
```

Los datos de Kaggle deben descargarse por separado y no deben subirse al repositorio.

## Documentacion

- [Backend](backend/README.md)
- [Frontend](frontend/README.md)
- [Docker](docker/README.md)
- [Training](training/README.md)
- [Arquitectura JADNet](docs/jadnet_architecture.md)

## Estado de los servicios

Las carpetas backend y docker definen la organizacion prevista. Las APIs y la orquestacion se implementaran en una siguiente etapa.

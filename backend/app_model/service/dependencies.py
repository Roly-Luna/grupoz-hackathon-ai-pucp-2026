"""FastAPI dependencies: the model and the storage loaded at startup, read from ``app.state``."""

from typing import Annotated

from fastapi import Depends, Request, status

from service.handlers import Forecaster, http_error
from service.repository import ForecastRepository


def optional_forecaster(request: Request) -> Forecaster | None:
    """Return the loaded model, if any.

    Args:
        request: The incoming request.

    Returns:
        The forecaster, or None when it is not loaded.
    """
    return getattr(request.app.state, "forecaster", None)


def optional_repository(request: Request) -> ForecastRepository | None:
    """Return the storage, if any.

    Args:
        request: The incoming request.

    Returns:
        The repository, or None when it is not configured.
    """
    return getattr(request.app.state, "repository", None)


def required_forecaster(forecaster: Annotated[Forecaster | None, Depends(optional_forecaster)]) -> Forecaster:
    """Return the loaded model or fail with 503.

    Args:
        forecaster: The forecaster, or None.

    Returns:
        The forecaster.

    Raises:
        HTTPException: 503 when the model is not loaded.
    """
    if forecaster is None:
        raise http_error(status.HTTP_503_SERVICE_UNAVAILABLE, "The model is not loaded")
    return forecaster


def required_repository(repository: Annotated[ForecastRepository | None, Depends(optional_repository)],
                        ) -> ForecastRepository:
    """Return the storage or fail with 503.

    Args:
        repository: The repository, or None.

    Returns:
        The repository.

    Raises:
        HTTPException: 503 when the database is not configured.
    """
    if repository is None:
        raise http_error(status.HTTP_503_SERVICE_UNAVAILABLE, "The database is not configured")
    return repository


MaybeForecaster = Annotated[Forecaster | None, Depends(optional_forecaster)]
MaybeRepository = Annotated[ForecastRepository | None, Depends(optional_repository)]
ForecasterDep = Annotated[Forecaster, Depends(required_forecaster)]
RepositoryDep = Annotated[ForecastRepository, Depends(required_repository)]

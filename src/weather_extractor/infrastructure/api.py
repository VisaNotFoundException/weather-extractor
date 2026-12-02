from __future__ import annotations

import csv
import io
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from weather_extractor.application.pipeline import RunWeatherPipelineUseCase
from weather_extractor.config import AppSettings
from weather_extractor.domain import (
    CityNotFoundError,
    FreshnessMetadata,
    SortField,
    UpstreamApiError,
    WeatherFilterCriteria,
)
from weather_extractor.infrastructure.cache import InMemoryTTLCache
from weather_extractor.infrastructure.logging_config import configure_logging
from weather_extractor.infrastructure.open_meteo import (
    OpenMeteoGeocodingClient,
    OpenMeteoWeatherClient,
)
from weather_extractor.infrastructure.outputs import (
    CsvWeatherSink,
    MatplotlibChartRenderer,
)

LOGGER = logging.getLogger("weather_extractor.api")
_SHARED_CHART_RENDERER = MatplotlibChartRenderer()


class WeatherRowDto(BaseModel):
    """OpenAPI schema representing a processed city weather record."""

    model_config = ConfigDict(populate_by_name=True)

    city: str = Field(..., alias="City", examples=["Rio de Janeiro"])
    temperature_c: float = Field(..., alias="Temperature (C)", examples=[28.4])
    temperature_f: float = Field(..., alias="Temperature (F)", examples=[83.1])
    humidity_pct: float = Field(..., alias="Humidity (%)", examples=[65.0])
    wind_speed_ms: float = Field(..., alias="Wind Speed (m/s)", examples=[4.2])
    wind_speed_mph: float = Field(..., alias="Wind Speed (mph)", examples=[9.4])


class WeatherListResponse(BaseModel):
    """OpenAPI envelope for JSON weather queries including freshness telemetry."""

    count: int
    cache_status: str
    observed_at: str | None = None
    items: list[WeatherRowDto]


class ErrorResponse(BaseModel):
    """OpenAPI contract for 4xx/5xx error payloads."""

    detail: str = Field(..., examples=["City 'Unknown' was not found"])


_QUERY_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    404: {"model": ErrorResponse, "description": "City not found when strict=true or all invalid"},
    502: {"model": ErrorResponse, "description": "Upstream Open-Meteo API failure"},
}

_CHART_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    404: {"model": ErrorResponse, "description": "City not found or no weather rows matched"},
    502: {"model": ErrorResponse, "description": "Upstream Open-Meteo API failure"},
}


def _build_runtime_use_case(
    settings: AppSettings,
) -> tuple[RunWeatherPipelineUseCase, OpenMeteoWeatherClient, OpenMeteoGeocodingClient]:
    weather_client = OpenMeteoWeatherClient(
        base_url=settings.open_meteo_base_url,
        connect_timeout=settings.http_connect_timeout_seconds,
        read_timeout=settings.http_read_timeout_seconds,
        max_retries=settings.http_max_retries,
        batch_size=settings.http_batch_size,
    )
    geocoding_client = OpenMeteoGeocodingClient(
        geocoding_url=settings.open_meteo_geocoding_url,
        connect_timeout=settings.http_connect_timeout_seconds,
        read_timeout=settings.http_read_timeout_seconds,
        max_retries=settings.http_max_retries,
    )
    use_case = RunWeatherPipelineUseCase(
        weather_provider=weather_client,
        geocoding_provider=geocoding_client,
        sink=CsvWeatherSink(),
        chart_renderer=_SHARED_CHART_RENDERER,
        cache=InMemoryTTLCache(settings.cache_ttl_seconds),
    )
    return use_case, weather_client, geocoding_client


def resolve_use_case(request: Request) -> RunWeatherPipelineUseCase:
    use_case: RunWeatherPipelineUseCase | None = getattr(request.app.state, "use_case", None)
    if use_case is None:
        settings = AppSettings.from_env()
        use_case, _, _ = _build_runtime_use_case(settings)
        request.app.state.use_case = use_case
    return use_case


def _init_app_state(
    fastapi_app: FastAPI,
    use_case_override: RunWeatherPipelineUseCase | None,
) -> tuple[OpenMeteoWeatherClient, OpenMeteoGeocodingClient] | None:
    if use_case_override is not None:
        fastapi_app.state.use_case = use_case_override
        return None
    use_case, weather_cli, geo_cli = _build_runtime_use_case(AppSettings.from_env())
    fastapi_app.state.use_case = use_case
    return (weather_cli, geo_cli)


def _close_clients(
    clients: tuple[OpenMeteoWeatherClient, OpenMeteoGeocodingClient] | None,
) -> None:
    if clients is None:
        return
    clients[0].close()
    clients[1].close()


def _build_lifespan(
    use_case_override: RunWeatherPipelineUseCase | None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        configure_logging(json_format=True)
        clients_to_close = _init_app_state(fastapi_app, use_case_override)
        try:
            yield
        finally:
            _close_clients(clients_to_close)

    return lifespan


def create_app(use_case_override: RunWeatherPipelineUseCase | None = None) -> FastAPI:
    app = FastAPI(
        title="Weather Extractor API",
        description=(
            "Weather ETL service backed by Open-Meteo batching, vectorized pandas "
            "transforms, bounded TTL caching, and object-oriented Matplotlib rendering."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=_build_lifespan(use_case_override),
    )
    _attach_request_id_middleware(app)
    _register_routes(app)
    return app


def _attach_request_id_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_id_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        req_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-Id"] = req_id
        LOGGER.info(
            "http_request method=%s path=%s status=%d elapsed_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            extra={"request_id": req_id},
        )
        return response


def _register_routes(app: FastAPI) -> None:
    app.add_api_route("/health", health_endpoint, methods=["GET"], tags=["Operations"])
    app.add_api_route(
        "/weather",
        get_weather_endpoint,
        methods=["GET"],
        response_model=WeatherListResponse,
        responses=_QUERY_ERROR_RESPONSES,
        tags=["Weather"],
        summary="Get processed and ranked current weather as JSON",
    )
    app.add_api_route(
        "/weather/csv",
        download_csv_endpoint,
        methods=["GET"],
        responses={200: {"content": {"text/csv": {}}}, **_QUERY_ERROR_RESPONSES},
        tags=["Weather"],
        summary="Stream processed weather dataset as CSV",
    )
    app.add_api_route(
        "/weather/chart",
        get_chart_endpoint,
        methods=["GET"],
        responses={200: {"content": {"image/png": {}}}, **_CHART_ERROR_RESPONSES},
        tags=["Weather"],
        summary="Render temperature bar chart as PNG preserving filter and sort criteria",
    )


def health_endpoint() -> dict[str, str]:
    """Liveness & readiness check."""
    return {"status": "ok"}


# Sync def lets FastAPI run blocking requests in the worker threadpool without stalling the loop.
def get_weather_endpoint(
    response: Response,
    use_case: Annotated[RunWeatherPipelineUseCase, Depends(resolve_use_case)],
    *,
    cities: Annotated[list[str] | None, Query(description="Repeat ?cities=A&cities=B")] = None,
    min_temp: Annotated[float | None, Query(description="Minimum temperature (°C)")] = None,
    max_temp: Annotated[float | None, Query(description="Maximum temperature (°C)")] = None,
    max_humidity: Annotated[float | None, Query(description="Maximum humidity (%)")] = None,
    sort_by: Annotated[SortField, Query(description="Ranking field")] = SortField.TEMPERATURE_C,
    ascending: Annotated[bool, Query(description="Ascending sort order")] = False,
    limit: Annotated[int | None, Query(ge=1, le=200)] = None,
    strict: Annotated[bool, Query(description="Fail if any city is unresolved")] = False,
) -> WeatherListResponse:
    criteria = WeatherFilterCriteria(
        min_temp_c=min_temp,
        max_temp_c=max_temp,
        max_humidity_pct=max_humidity,
        sort_by=sort_by,
        ascending=ascending,
        limit=limit,
    )
    df, metadata = _execute_safely(use_case, cities, criteria, strict=strict)
    _apply_freshness_headers(response, metadata)
    records = [WeatherRowDto.model_validate(row) for row in df.to_dict(orient="records")]
    return WeatherListResponse(
        count=len(records),
        cache_status=metadata.cache_status,
        observed_at=metadata.observed_at,
        items=records,
    )


def download_csv_endpoint(
    use_case: Annotated[RunWeatherPipelineUseCase, Depends(resolve_use_case)],
    *,
    cities: Annotated[list[str] | None, Query(description="Repeat ?cities=A&cities=B")] = None,
    min_temp: Annotated[float | None, Query(description="Minimum temperature (°C)")] = None,
    max_temp: Annotated[float | None, Query(description="Maximum temperature (°C)")] = None,
    max_humidity: Annotated[float | None, Query(description="Maximum humidity (%)")] = None,
    sort_by: Annotated[SortField, Query(description="Ranking field")] = SortField.TEMPERATURE_C,
    ascending: Annotated[bool, Query(description="Ascending sort order")] = False,
    limit: Annotated[int | None, Query(ge=1, le=200)] = None,
    strict: Annotated[bool, Query(description="Fail if any city is unresolved")] = False,
) -> StreamingResponse:
    criteria = WeatherFilterCriteria(
        min_temp_c=min_temp,
        max_temp_c=max_temp,
        max_humidity_pct=max_humidity,
        sort_by=sort_by,
        ascending=ascending,
        limit=limit,
    )
    df, metadata = _execute_safely(use_case, cities, criteria, strict=strict)
    headers = {"Content-Disposition": 'attachment; filename="weather_data.csv"'}
    _apply_freshness_headers_dict(headers, metadata)
    return StreamingResponse(
        _iter_csv_rows(df),
        media_type="text/csv; charset=utf-8",
        headers=headers,
    )


def get_chart_endpoint(
    use_case: Annotated[RunWeatherPipelineUseCase, Depends(resolve_use_case)],
    *,
    cities: Annotated[list[str] | None, Query(description="Repeat ?cities=A&cities=B")] = None,
    min_temp: Annotated[float | None, Query(description="Minimum temperature (°C)")] = None,
    max_temp: Annotated[float | None, Query(description="Maximum temperature (°C)")] = None,
    max_humidity: Annotated[float | None, Query(description="Maximum humidity (%)")] = None,
    sort_by: Annotated[SortField, Query(description="Ranking field")] = SortField.TEMPERATURE_C,
    ascending: Annotated[bool, Query(description="Ascending sort order")] = False,
    limit: Annotated[int | None, Query(ge=1, le=200)] = None,
    strict: Annotated[bool, Query(description="Fail if any city is unresolved")] = False,
) -> Response:
    criteria = WeatherFilterCriteria(
        min_temp_c=min_temp,
        max_temp_c=max_temp,
        max_humidity_pct=max_humidity,
        sort_by=sort_by,
        ascending=ascending,
        limit=limit,
    )
    df, metadata = _execute_safely(use_case, cities, criteria, strict=strict)
    if df.empty:
        raise HTTPException(status_code=404, detail="No weather rows matched the filter")
    headers: dict[str, str] = {}
    _apply_freshness_headers_dict(headers, metadata)
    return Response(
        content=_SHARED_CHART_RENDERER.render_png(df),
        media_type="image/png",
        headers=headers,
    )


def _iter_csv_rows(df: pd.DataFrame) -> Iterator[bytes]:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(df.columns.tolist())
    yield buffer.getvalue().encode("utf-8")
    for row in df.itertuples(index=False, name=None):
        buffer.seek(0)
        buffer.truncate(0)
        writer.writerow(row)
        yield buffer.getvalue().encode("utf-8")


def _apply_freshness_headers(response: Response, metadata: FreshnessMetadata) -> None:
    response.headers["X-Cache"] = metadata.cache_status
    if metadata.observed_at:
        response.headers["X-Data-Observed-At"] = metadata.observed_at


def _apply_freshness_headers_dict(headers: dict[str, str], metadata: FreshnessMetadata) -> None:
    headers["X-Cache"] = metadata.cache_status
    if metadata.observed_at:
        headers["X-Data-Observed-At"] = metadata.observed_at


def _execute_safely(
    use_case: RunWeatherPipelineUseCase,
    cities: list[str] | None,
    criteria: WeatherFilterCriteria,
    strict: bool,
) -> tuple[pd.DataFrame, FreshnessMetadata]:
    try:
        return use_case.execute_with_metadata(city_names=cities, criteria=criteria, strict=strict)
    except CityNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except UpstreamApiError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


app = create_app()

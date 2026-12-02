from __future__ import annotations

import threading
from types import TracebackType
from typing import Any, Self

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from weather_extractor.domain import (
    CityCoordinate,
    CityNotFoundError,
    UpstreamApiError,
    WeatherCachePort,
    WeatherMeasurement,
)
from weather_extractor.infrastructure.cache import InMemoryTTLCache


def build_resilient_session(max_retries: int, pool_size: int = 16) -> requests.Session:
    """Create a pooled HTTP session with exponential backoff and Retry-After support."""
    session = requests.Session()
    retry_strategy = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=retry_strategy,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"Accept": "application/json", "User-Agent": "weather-extractor/0.1"})
    return session


class _ThreadLocalSessionPool:
    """Provides one requests.Session per worker thread because Session is not thread-safe."""

    def __init__(self, max_retries: int, injected_session: requests.Session | None = None) -> None:
        self._max_retries = max_retries
        self._injected = injected_session
        self._local = threading.local()
        self._created: list[requests.Session] = []
        self._lock = threading.Lock()

    def get(self) -> requests.Session:
        if self._injected is not None:
            return self._injected
        session: requests.Session | None = getattr(self._local, "session", None)
        if session is None:
            session = build_resilient_session(max_retries=self._max_retries)
            self._local.session = session
            with self._lock:
                self._created.append(session)
        return session

    def close_all(self) -> None:
        if self._injected is not None:
            self._injected.close()
            return
        with self._lock:
            for session in self._created:
                session.close()
            self._created.clear()


class OpenMeteoWeatherClient:
    """Resilient Open-Meteo adapter using coordinate batching and thread-local sessions."""

    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout: float = 3.0,
        read_timeout: float = 10.0,
        max_retries: int = 3,
        batch_size: int = 50,
        session: requests.Session | None = None,
    ) -> None:
        self._base_url = base_url
        self._timeout = (connect_timeout, read_timeout)
        self._batch_size = max(1, batch_size)
        self._sessions = _ThreadLocalSessionPool(max_retries=max_retries, injected_session=session)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._sessions.close_all()

    def fetch_current_weather(
        self, cities: tuple[CityCoordinate, ...]
    ) -> tuple[WeatherMeasurement, ...]:
        """Fetch current weather in ceil(N / batch_size) HTTP requests."""
        if not cities:
            return ()
        measurements: list[WeatherMeasurement] = []
        for idx in range(0, len(cities), self._batch_size):
            measurements.extend(self._fetch_chunk(cities[idx : idx + self._batch_size]))
        return tuple(measurements)

    def _fetch_chunk(self, chunk: tuple[CityCoordinate, ...]) -> list[WeatherMeasurement]:
        params = self._build_forecast_params(chunk)
        payload = self._get_json(self._base_url, params, "Open-Meteo weather request failed")
        return self._map_chunk_payload(chunk, payload)

    @staticmethod
    def _build_forecast_params(chunk: tuple[CityCoordinate, ...]) -> dict[str, str]:
        # Open-Meteo defaults wind_speed_10m to km/h; request m/s explicitly per spec.
        return {
            "latitude": ",".join(f"{c.latitude:.4f}" for c in chunk),
            "longitude": ",".join(f"{c.longitude:.4f}" for c in chunk),
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            "wind_speed_unit": "ms",
        }

    def _get_json(self, url: str, params: dict[str, Any], err_prefix: str) -> Any:
        try:
            response = self._sessions.get().get(url, params=params, timeout=self._timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise UpstreamApiError(f"{err_prefix}: {exc}") from exc

    def _map_chunk_payload(
        self, chunk: tuple[CityCoordinate, ...], payload: Any
    ) -> list[WeatherMeasurement]:
        # Open-Meteo returns a dict for 1 coordinate and a JSON array for 2+ coordinates.
        items = payload if isinstance(payload, list) else [payload]
        if len(items) != len(chunk):
            raise UpstreamApiError(
                f"Open-Meteo batch mismatch: expected {len(chunk)}, got {len(items)}"
            )
        return [self._parse_measurement(c, item) for c, item in zip(chunk, items, strict=True)]

    @staticmethod
    def _parse_measurement(city: CityCoordinate, item: dict[str, Any]) -> WeatherMeasurement:
        current = item.get("current")
        if not isinstance(current, dict):
            raise UpstreamApiError(f"Missing 'current' block for city '{city.city}'")
        try:
            observed_at = current.get("time")
            return WeatherMeasurement(
                city=city.city,
                latitude=city.latitude,
                longitude=city.longitude,
                temperature_c=float(current["temperature_2m"]),
                humidity_pct=float(current["relative_humidity_2m"]),
                wind_speed_ms=float(current["wind_speed_10m"]),
                observed_at=str(observed_at) if observed_at is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise UpstreamApiError(f"Malformed weather payload for '{city.city}': {exc}") from exc


class OpenMeteoGeocodingClient:
    """Geocoding adapter with bounded TTL cache and thread-local HTTP sessions."""

    def __init__(
        self,
        geocoding_url: str,
        *,
        connect_timeout: float = 3.0,
        read_timeout: float = 10.0,
        max_retries: int = 3,
        cache_ttl_seconds: int = 3600,
        cache: WeatherCachePort[str, CityCoordinate] | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._geocoding_url = geocoding_url
        self._timeout = (connect_timeout, read_timeout)
        self._sessions = _ThreadLocalSessionPool(max_retries=max_retries, injected_session=session)
        self._cache: WeatherCachePort[str, CityCoordinate] = (
            cache if cache is not None else InMemoryTTLCache(cache_ttl_seconds)
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._sessions.close_all()

    def resolve_city(self, city_name: str) -> CityCoordinate:
        normalized = self._normalize_name(city_name)
        cache_key = normalized.casefold()
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        coordinate = self._fetch_coordinate(normalized)
        self._cache.set(cache_key, coordinate)
        return coordinate

    @staticmethod
    def _normalize_name(city_name: str) -> str:
        normalized = city_name.strip()
        if not normalized:
            raise CityNotFoundError("City name cannot be empty")
        return normalized

    def _fetch_coordinate(self, normalized: str) -> CityCoordinate:
        params: dict[str, str | int] = {"name": normalized, "count": 1, "language": "en"}
        try:
            response = self._sessions.get().get(
                self._geocoding_url, params=params, timeout=self._timeout
            )
            response.raise_for_status()
            payload: Any = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise UpstreamApiError(
                f"Open-Meteo geocoding failed for '{normalized}': {exc}"
            ) from exc
        return self._extract_first_result(normalized, payload)

    @staticmethod
    def _extract_first_result(city_name: str, payload: Any) -> CityCoordinate:
        results = payload.get("results") if isinstance(payload, dict) else None
        if not results:
            raise CityNotFoundError(f"City '{city_name}' was not found in Open-Meteo Geocoding")
        first = results[0]
        return CityCoordinate(
            city=str(first["name"]),
            latitude=float(first["latitude"]),
            longitude=float(first["longitude"]),
        )

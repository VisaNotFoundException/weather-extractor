from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class SortField(StrEnum):
    """Supported columns for deterministic weather ranking."""

    CITY = "City"
    TEMPERATURE_C = "Temperature (C)"
    TEMPERATURE_F = "Temperature (F)"
    HUMIDITY = "Humidity (%)"
    WIND_SPEED_MS = "Wind Speed (m/s)"
    WIND_SPEED_MPH = "Wind Speed (mph)"


@dataclass(frozen=True, slots=True)
class CityCoordinate:
    """Immutable value object representing a city and its geographic coordinates."""

    city: str
    latitude: float
    longitude: float


# Predefined 10-city catalog required by the exercise specification.
DEFAULT_CITIES: tuple[CityCoordinate, ...] = (
    CityCoordinate(city="New York", latitude=40.7128, longitude=-74.0060),
    CityCoordinate(city="Tokyo", latitude=35.6895, longitude=139.6917),
    CityCoordinate(city="London", latitude=51.5074, longitude=-0.1278),
    CityCoordinate(city="Paris", latitude=48.8566, longitude=2.3522),
    CityCoordinate(city="Berlin", latitude=52.5200, longitude=13.4050),
    CityCoordinate(city="Sydney", latitude=-33.8688, longitude=151.2093),
    CityCoordinate(city="Mumbai", latitude=19.0760, longitude=72.8777),
    CityCoordinate(city="Cape Town", latitude=-33.9249, longitude=18.4241),
    CityCoordinate(city="Moscow", latitude=55.7558, longitude=37.6173),
    CityCoordinate(city="Rio de Janeiro", latitude=-22.9068, longitude=-43.1729),
)

DEFAULT_CITY_LOOKUP: dict[str, CityCoordinate] = {
    item.city.casefold(): item for item in DEFAULT_CITIES
}


@dataclass(frozen=True, slots=True)
class WeatherMeasurement:
    """Immutable weather snapshot including upstream observation timestamp for freshness."""

    city: str
    latitude: float
    longitude: float
    temperature_c: float
    humidity_pct: float
    wind_speed_ms: float
    observed_at: str | None = None


@dataclass(frozen=True, slots=True)
class WeatherFilterCriteria:
    """Filtering and deterministic sorting criteria applied to weather rows."""

    min_temp_c: float | None = None
    max_temp_c: float | None = None
    max_humidity_pct: float | None = None
    sort_by: SortField = SortField.TEMPERATURE_C
    ascending: bool = False
    limit: int | None = None


@dataclass(frozen=True, slots=True)
class FreshnessMetadata:
    """Data freshness and cache telemetry for API headers and JSON envelopes."""

    cache_status: str
    observed_at: str | None


class WeatherExtractorError(Exception):
    """Base domain exception for weather extraction failures."""


class UpstreamApiError(WeatherExtractorError):
    """Raised when an upstream weather or geocoding HTTP API fails."""


class CityNotFoundError(WeatherExtractorError):
    """Raised when a city name cannot be resolved via geocoding."""


class WeatherProviderPort(Protocol):
    """Port for fetching current weather measurements in coordinate batches."""

    def fetch_current_weather(
        self, cities: tuple[CityCoordinate, ...]
    ) -> tuple[WeatherMeasurement, ...]: ...


class GeocodingPort(Protocol):
    """Port for resolving city names into geographic coordinates."""

    def resolve_city(self, city_name: str) -> CityCoordinate: ...


class WeatherCachePort[K, V](Protocol):
    """Port for TTL caching decoupled from the underlying storage engine."""

    def get(self, key: K) -> V | None: ...

    def set(self, key: K, value: V) -> None: ...

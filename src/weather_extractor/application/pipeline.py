from __future__ import annotations

import logging
import time

import pandas as pd

from weather_extractor.application.ports import WeatherChartPort, WeatherSinkPort
from weather_extractor.domain import (
    DEFAULT_CITIES,
    DEFAULT_CITY_LOOKUP,
    CityCoordinate,
    CityNotFoundError,
    FreshnessMetadata,
    GeocodingPort,
    SortField,
    WeatherCachePort,
    WeatherFilterCriteria,
    WeatherMeasurement,
    WeatherProviderPort,
)

LOGGER = logging.getLogger("weather_extractor.pipeline")

OUTPUT_COLUMNS: tuple[str, ...] = (
    "City",
    "Temperature (C)",
    "Temperature (F)",
    "Humidity (%)",
    "Wind Speed (m/s)",
    "Wind Speed (mph)",
)

_MS_TO_MPH_FACTOR = 2.23694


class _NoOpCache[K, V]:
    """Null-object cache used when no cache port is configured."""

    def get(self, key: K) -> V | None:
        return None

    def set(self, key: K, value: V) -> None:
        return None


class WeatherTransformer:
    """Vectorized pandas transformer preserving precision prior to display rounding."""

    @staticmethod
    def to_dataframe(measurements: tuple[WeatherMeasurement, ...]) -> pd.DataFrame:
        if not measurements:
            return pd.DataFrame(columns=list(OUTPUT_COLUMNS))

        raw_df = pd.DataFrame.from_records(
            [
                (m.city, m.temperature_c, m.humidity_pct, m.wind_speed_ms)
                for m in measurements
            ],
            columns=["City", "Temperature (C)", "Humidity (%)", "Wind Speed (m/s)"],
        )
        return WeatherTransformer._compute_derived_columns(raw_df)

    @staticmethod
    def _compute_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
        # Compute derived units from unrounded raw floats first to avoid rounding drift.
        raw_temp_c = df["Temperature (C)"].astype("float64")
        raw_wind_ms = df["Wind Speed (m/s)"].astype("float64")
        df["Temperature (F)"] = (raw_temp_c * 9.0 / 5.0 + 32.0).round(1)
        df["Wind Speed (mph)"] = (raw_wind_ms * _MS_TO_MPH_FACTOR).round(1)
        df["Temperature (C)"] = raw_temp_c.round(1)
        df["Humidity (%)"] = df["Humidity (%)"].astype("float64").round(1)
        df["Wind Speed (m/s)"] = raw_wind_ms.round(2)
        return df.reindex(columns=list(OUTPUT_COLUMNS))

    @staticmethod
    def filter_and_rank(df: pd.DataFrame, criteria: WeatherFilterCriteria) -> pd.DataFrame:
        if df.empty:
            return df
        filtered = df.loc[WeatherTransformer._build_mask(df, criteria)]
        return WeatherTransformer._rank_and_limit(filtered, criteria).reset_index(drop=True)

    @staticmethod
    def _build_mask(df: pd.DataFrame, criteria: WeatherFilterCriteria) -> pd.Series[bool]:
        mask = pd.Series(True, index=df.index)
        if criteria.min_temp_c is not None:
            mask &= df["Temperature (C)"] >= criteria.min_temp_c
        if criteria.max_temp_c is not None:
            mask &= df["Temperature (C)"] <= criteria.max_temp_c
        if criteria.max_humidity_pct is not None:
            mask &= df["Humidity (%)"] <= criteria.max_humidity_pct
        return mask

    @staticmethod
    def _rank_and_limit(df: pd.DataFrame, criteria: WeatherFilterCriteria) -> pd.DataFrame:
        limit = criteria.limit
        sort_col = criteria.sort_by.value
        # Use keep='all' so ties at the K-th boundary survive for deterministic City tie-breaking.
        if limit is not None and 0 < limit < len(df) and criteria.sort_by is not SortField.CITY:
            selector = df.nsmallest if criteria.ascending else df.nlargest
            candidates = selector(limit, sort_col, keep="all")
        else:
            candidates = df
        ranked = candidates.sort_values(
            by=[sort_col, "City"],
            ascending=[criteria.ascending, True],
            kind="mergesort",
        )
        return ranked.head(limit) if limit is not None and limit > 0 else ranked


class RunWeatherPipelineUseCase:
    """Orchestrates resolution, cached extraction, vectorized transforms, and sinks."""

    def __init__(
        self,
        weather_provider: WeatherProviderPort,
        geocoding_provider: GeocodingPort,
        sink: WeatherSinkPort,
        chart_renderer: WeatherChartPort | None = None,
        cache: WeatherCachePort[CityCoordinate, WeatherMeasurement] | None = None,
    ) -> None:
        self._weather_provider = weather_provider
        self._geocoding_provider = geocoding_provider
        self._sink = sink
        self._chart_renderer = chart_renderer
        self._city_cache: WeatherCachePort[CityCoordinate, WeatherMeasurement] = (
            cache if cache is not None else _NoOpCache()
        )

    def execute_with_metadata(
        self,
        city_names: list[str] | None = None,
        criteria: WeatherFilterCriteria | None = None,
        strict: bool = False,
    ) -> tuple[pd.DataFrame, FreshnessMetadata]:
        started = time.perf_counter()
        coordinates = self._resolve_cities(city_names, strict=strict)
        measurements, cache_status = self._fetch_with_cache(coordinates)
        raw_df = WeatherTransformer.to_dataframe(measurements)
        result = WeatherTransformer.filter_and_rank(raw_df, criteria or WeatherFilterCriteria())
        metadata = self._build_metadata(measurements, cache_status)
        LOGGER.info(
            "pipeline_completed cities=%d cache=%s elapsed_ms=%.2f",
            len(result),
            cache_status,
            (time.perf_counter() - started) * 1000,
        )
        return result, metadata

    def execute_dataframe(
        self,
        city_names: list[str] | None = None,
        criteria: WeatherFilterCriteria | None = None,
        strict: bool = False,
    ) -> pd.DataFrame:
        df, _ = self.execute_with_metadata(city_names=city_names, criteria=criteria, strict=strict)
        return df

    def execute_and_export(
        self,
        output_csv_path: str,
        city_names: list[str] | None = None,
        criteria: WeatherFilterCriteria | None = None,
        output_chart_path: str | None = None,
        strict: bool = False,
    ) -> tuple[pd.DataFrame, str, str | None]:
        df = self.execute_dataframe(city_names=city_names, criteria=criteria, strict=strict)
        csv_path = self._sink.save_csv(df, output_csv_path)
        chart_path = (
            self._chart_renderer.save_png(df, output_chart_path)
            if output_chart_path and self._chart_renderer is not None and not df.empty
            else None
        )
        return df, csv_path, chart_path

    @staticmethod
    def _build_metadata(
        measurements: tuple[WeatherMeasurement, ...], cache_status: str
    ) -> FreshnessMetadata:
        timestamps = [m.observed_at for m in measurements if m.observed_at]
        return FreshnessMetadata(
            cache_status=cache_status,
            observed_at=max(timestamps) if timestamps else None,
        )

    def _resolve_cities(
        self, city_names: list[str] | None, strict: bool
    ) -> tuple[CityCoordinate, ...]:
        if not city_names:
            return DEFAULT_CITIES
        resolved = self._collect_resolved_cities(city_names, strict)
        if not resolved:
            raise CityNotFoundError("No valid cities could be resolved from the input list")
        return tuple(resolved)

    def _collect_resolved_cities(
        self, city_names: list[str], strict: bool
    ) -> list[CityCoordinate]:
        resolved: list[CityCoordinate] = []
        seen_inputs: set[str] = set()
        seen_coords: set[tuple[str, float, float]] = set()
        for raw_name in city_names:
            coord = self._resolve_unique_city(raw_name, seen_inputs, seen_coords, strict)
            if coord is not None:
                resolved.append(coord)
        return resolved

    def _resolve_unique_city(
        self,
        raw_name: str,
        seen_inputs: set[str],
        seen_coords: set[tuple[str, float, float]],
        strict: bool,
    ) -> CityCoordinate | None:
        cleaned = raw_name.strip()
        key = cleaned.casefold()
        if not cleaned or key in seen_inputs:
            return None
        seen_inputs.add(key)
        coord = self._lookup_or_geocode(cleaned, key, strict)
        if coord is None:
            return None
        # Deduplicate resolved coordinates too so aliases like 'NYC' and 'New York' collapse to one.
        coord_key = (coord.city.casefold(), round(coord.latitude, 4), round(coord.longitude, 4))
        if coord_key in seen_coords:
            return None
        seen_coords.add(coord_key)
        return coord

    def _lookup_or_geocode(
        self, cleaned: str, key: str, strict: bool
    ) -> CityCoordinate | None:
        known = DEFAULT_CITY_LOOKUP.get(key)
        if known is not None:
            return known
        try:
            return self._geocoding_provider.resolve_city(cleaned)
        except CityNotFoundError:
            if strict:
                raise
            LOGGER.warning("city_skipped_not_found city=%s", cleaned)
            return None

    def _fetch_with_cache(
        self, coordinates: tuple[CityCoordinate, ...]
    ) -> tuple[tuple[WeatherMeasurement, ...], str]:
        cached_map, missing = self._partition_cache_hits(coordinates)
        status = self._resolve_cache_status(len(cached_map), len(missing))
        LOGGER.info("weather_cache_lookup hits=%d misses=%d", len(cached_map), len(missing))
        if missing:
            for item in self._weather_provider.fetch_current_weather(tuple(missing)):
                coord = CityCoordinate(item.city, item.latitude, item.longitude)
                self._city_cache.set(coord, item)
                cached_map[coord] = item
        return tuple(cached_map[coord] for coord in coordinates), status

    @staticmethod
    def _resolve_cache_status(hits: int, misses: int) -> str:
        if misses == 0:
            return "HIT"
        return "PARTIAL" if hits > 0 else "MISS"

    def _partition_cache_hits(
        self, coordinates: tuple[CityCoordinate, ...]
    ) -> tuple[dict[CityCoordinate, WeatherMeasurement], list[CityCoordinate]]:
        hits: dict[CityCoordinate, WeatherMeasurement] = {}
        misses: list[CityCoordinate] = []
        for coord in coordinates:
            hit = self._city_cache.get(coord)
            if hit is not None:
                hits[coord] = hit
            else:
                misses.append(coord)
        return hits, misses

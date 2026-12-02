from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import responses
from fastapi.testclient import TestClient

from main import main as cli_main
from weather_extractor.application.pipeline import OUTPUT_COLUMNS, RunWeatherPipelineUseCase
from weather_extractor.domain import (
    DEFAULT_CITIES,
    CityCoordinate,
    CityNotFoundError,
    SortField,
    UpstreamApiError,
    WeatherFilterCriteria,
    WeatherMeasurement,
)
from weather_extractor.infrastructure.api import create_app
from weather_extractor.infrastructure.cache import InMemoryTTLCache
from weather_extractor.infrastructure.open_meteo import (
    OpenMeteoGeocodingClient,
    OpenMeteoWeatherClient,
)
from weather_extractor.infrastructure.outputs import CsvWeatherSink, MatplotlibChartRenderer

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"


def _sample_item(
    temp_c: float,
    humidity: float,
    wind_ms: float,
    observed_at: str = "2026-12-02T15:00",
) -> dict[str, Any]:
    return {
        "current": {
            "time": observed_at,
            "temperature_2m": temp_c,
            "relative_humidity_2m": humidity,
            "wind_speed_10m": wind_ms,
        }
    }


def _build_use_case(cache_ttl: int = 300, batch_size: int = 50) -> RunWeatherPipelineUseCase:
    weather_client = OpenMeteoWeatherClient(
        base_url=WEATHER_URL, max_retries=0, batch_size=batch_size
    )
    geocoding_client = OpenMeteoGeocodingClient(geocoding_url=GEOCODING_URL, max_retries=0)
    cache: InMemoryTTLCache[CityCoordinate, WeatherMeasurement] = InMemoryTTLCache(cache_ttl)
    return RunWeatherPipelineUseCase(
        weather_provider=weather_client,
        geocoding_provider=geocoding_client,
        sink=CsvWeatherSink(),
        chart_renderer=MatplotlibChartRenderer(),
        cache=cache,
    )


@responses.activate
def test_batch_weather_fetch_and_no_double_rounding(tmp_path: Path) -> None:
    # 10.04 C -> F from raw = 50.072 -> 50.1 (would be 50.0 if double-rounded via 10.0 C).
    responses.add(
        responses.GET,
        WEATHER_URL,
        json=[_sample_item(10.04, 80.0, 5.0), _sample_item(15.0, 60.0, 3.0)],
        status=200,
    )

    df, saved_csv, saved_chart = _build_use_case().execute_and_export(
        output_csv_path=str(tmp_path / "weather_data.csv"),
        city_names=[c.city for c in DEFAULT_CITIES[:2]],
        output_chart_path=str(tmp_path / "weather_chart.png"),
    )

    assert len(responses.calls) == 1
    assert "wind_speed_unit=ms" in (responses.calls[0].request.url or "")
    assert tuple(df.columns) == OUTPUT_COLUMNS
    assert list(df["City"]) == ["Tokyo", "New York"]
    assert df.loc[1, "Temperature (C)"] == pytest.approx(10.0)
    assert df.loc[1, "Temperature (F)"] == pytest.approx(50.1)
    assert Path(saved_csv).exists()
    assert saved_chart is not None and Path(saved_chart).read_bytes().startswith(b"\x89PNG")


@responses.activate
def test_multi_chunk_batching_and_retry_on_429() -> None:
    responses.add(responses.GET, WEATHER_URL, status=429, headers={"Retry-After": "0"})
    responses.add(
        responses.GET,
        WEATHER_URL,
        json=[_sample_item(10.0, 80.0, 5.0), _sample_item(15.0, 60.0, 3.0)],
        status=200,
    )
    responses.add(responses.GET, WEATHER_URL, json=_sample_item(12.0, 70.0, 4.0), status=200)

    with OpenMeteoWeatherClient(base_url=WEATHER_URL, max_retries=2, batch_size=2) as client:
        rows = client.fetch_current_weather(DEFAULT_CITIES[:3])

    assert len(responses.calls) == 3
    assert len(rows) == 3
    assert rows[2].observed_at == "2026-12-02T15:00"


@responses.activate
def test_top_k_tie_breaking_is_deterministic() -> None:
    responses.add(
        responses.GET,
        WEATHER_URL,
        json=[_sample_item(15.0, 70.0, 4.0), _sample_item(15.0, 60.0, 3.0)],
        status=200,
    )

    df = _build_use_case().execute_dataframe(
        city_names=["London", "Berlin"],
        criteria=WeatherFilterCriteria(limit=1),
    )
    assert list(df["City"]) == ["Berlin"]


@responses.activate
def test_alias_deduplication_collapses_same_resolved_city() -> None:
    responses.add(
        responses.GET,
        GEOCODING_URL,
        json={"results": [{"name": "New York", "latitude": 40.7128, "longitude": -74.0060}]},
        status=200,
    )
    responses.add(responses.GET, WEATHER_URL, json=_sample_item(10.0, 80.0, 5.0), status=200)

    df = _build_use_case().execute_dataframe(city_names=["NYC", "New York"])
    assert list(df["City"]) == ["New York"]
    assert len(df) == 1


@responses.activate
def test_malformed_payloads_raise_upstream_error() -> None:
    responses.add(responses.GET, WEATHER_URL, json={"unexpected": {}}, status=200)
    responses.add(responses.GET, WEATHER_URL, json=[_sample_item(1.0, 2.0, 3.0)], status=200)

    with OpenMeteoWeatherClient(base_url=WEATHER_URL, max_retries=0) as client:
        with pytest.raises(UpstreamApiError):
            client.fetch_current_weather(DEFAULT_CITIES[:1])
        with pytest.raises(UpstreamApiError):
            client.fetch_current_weather(DEFAULT_CITIES[:2])


def test_ttl_cache_purges_expired_before_live_eviction() -> None:
    now = [100.0]
    cache: InMemoryTTLCache[str, int] = InMemoryTTLCache(
        ttl_seconds=1, max_size=2, clock=lambda: now[0]
    )
    cache.set("a", 1)
    now[0] += 1.5
    cache.set("b", 2)
    cache.set("c", 3)

    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


@responses.activate
def test_partial_failure_and_strict_mode() -> None:
    responses.add(responses.GET, GEOCODING_URL, json={"results": []}, status=200)
    responses.add(responses.GET, WEATHER_URL, json=_sample_item(15.0, 60.0, 3.0), status=200)

    use_case = _build_use_case()
    df = use_case.execute_dataframe(city_names=["MissingCity", "Tokyo"], strict=False)
    assert list(df["City"]) == ["Tokyo"]

    with pytest.raises(CityNotFoundError):
        use_case.execute_dataframe(city_names=["MissingCity", "Tokyo"], strict=True)


@responses.activate
def test_fastapi_json_csv_chart_freshness_and_errors() -> None:
    responses.add(
        responses.GET,
        WEATHER_URL,
        json=[_sample_item(12.0, 70.0, 4.0), _sample_item(28.0, 50.0, 2.0)],
        status=200,
    )
    responses.add(responses.GET, GEOCODING_URL, json={"results": []}, status=200)

    with TestClient(create_app(use_case_override=_build_use_case())) as client:
        health = client.get("/health", headers={"X-Request-Id": "req-1"})
        assert health.status_code == 200
        assert health.headers["X-Request-Id"] == "req-1"

        first = client.get("/weather?cities=London&cities=Mumbai&max_temp=30")
        assert first.status_code == 200
        assert first.headers["X-Cache"] == "MISS"
        assert first.headers["X-Data-Observed-At"] == "2026-12-02T15:00"
        assert first.json()["cache_status"] == "MISS"

        csv_resp = client.get("/weather/csv?cities=London&cities=Mumbai")
        assert csv_resp.status_code == 200
        assert csv_resp.headers["X-Cache"] == "HIT"
        assert "Mumbai,28.0,82.4" in csv_resp.text

        chart_ok = client.get("/weather/chart?cities=London&cities=Mumbai")
        assert chart_ok.status_code == 200
        assert chart_ok.headers["content-type"] == "image/png"
        assert chart_ok.headers["X-Cache"] == "HIT"
        assert chart_ok.headers["X-Data-Observed-At"] == "2026-12-02T15:00"
        assert chart_ok.content.startswith(b"\x89PNG")

        chart_empty = client.get("/weather/chart?cities=London&min_temp=99")
        assert chart_empty.status_code == 404

        strict_404 = client.get("/weather?cities=NoSuchCity&strict=true")
        assert strict_404.status_code == 404


@responses.activate
def test_fastapi_502_on_upstream_failure_and_concurrent_chart_rendering() -> None:
    responses.add(responses.GET, WEATHER_URL, status=500)
    with TestClient(create_app(use_case_override=_build_use_case())) as client:
        err = client.get("/weather?cities=London")
        assert err.status_code == 502

    sample_df = _build_sample_df()
    renderer = MatplotlibChartRenderer()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(renderer.render_png, [sample_df] * 4))
    assert all(img.startswith(b"\x89PNG") for img in results)


def _build_sample_df() -> Any:
    import pandas as pd

    return pd.DataFrame(
        {
            "City": ["Mumbai", "London"],
            "Temperature (C)": [28.0, 12.0],
            "Temperature (F)": [82.4, 53.6],
            "Humidity (%)": [50.0, 70.0],
            "Wind Speed (m/s)": [2.0, 4.0],
            "Wind Speed (mph)": [4.5, 8.9],
        }
    )


@responses.activate
def test_cli_main_happy_and_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPEN_METEO_BASE_URL", WEATHER_URL)
    monkeypatch.setenv("HTTP_MAX_RETRIES", "0")
    responses.add(responses.GET, WEATHER_URL, json=_sample_item(15.0, 60.0, 3.0), status=200)
    responses.add(responses.GET, WEATHER_URL, status=500)

    out_csv = tmp_path / "cli_out.csv"
    exit_ok = cli_main(["--cities", "Tokyo", "--output", str(out_csv), "--max-temp", "30"])
    exit_err = cli_main(
        ["--cities", "Tokyo", "--output", str(out_csv), "--sort-by", SortField.CITY.value]
    )

    assert exit_ok == 0
    assert out_csv.exists()
    assert exit_err == 1

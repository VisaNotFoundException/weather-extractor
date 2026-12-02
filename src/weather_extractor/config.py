from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Immutable runtime settings loaded from .env and environment variables."""

    open_meteo_base_url: str
    open_meteo_geocoding_url: str
    http_connect_timeout_seconds: float
    http_read_timeout_seconds: float
    http_max_retries: int
    http_batch_size: int
    cache_ttl_seconds: int
    output_csv_path: str
    output_chart_path: str

    @classmethod
    def from_env(cls) -> AppSettings:
        """Load runtime configuration via python-dotenv with sensible defaults."""
        load_dotenv()
        return cls(
            open_meteo_base_url=os.getenv(
                "OPEN_METEO_BASE_URL", "https://api.open-meteo.com/v1/forecast"
            ),
            open_meteo_geocoding_url=os.getenv(
                "OPEN_METEO_GEOCODING_URL", "https://geocoding-api.open-meteo.com/v1/search"
            ),
            http_connect_timeout_seconds=float(
                os.getenv("HTTP_CONNECT_TIMEOUT_SECONDS", "3.0")
            ),
            http_read_timeout_seconds=float(os.getenv("HTTP_READ_TIMEOUT_SECONDS", "10.0")),
            http_max_retries=int(os.getenv("HTTP_MAX_RETRIES", "3")),
            http_batch_size=int(os.getenv("HTTP_BATCH_SIZE", "50")),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "300")),
            output_csv_path=os.getenv("OUTPUT_CSV_PATH", "weather_data.csv"),
            output_chart_path=os.getenv("OUTPUT_CHART_PATH", "weather_chart.png"),
        )

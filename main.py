from __future__ import annotations

import argparse
import sys

import uvicorn

from weather_extractor.application.pipeline import RunWeatherPipelineUseCase
from weather_extractor.config import AppSettings
from weather_extractor.domain import SortField, WeatherExtractorError, WeatherFilterCriteria
from weather_extractor.infrastructure.cache import InMemoryTTLCache
from weather_extractor.infrastructure.logging_config import configure_logging
from weather_extractor.infrastructure.open_meteo import (
    OpenMeteoGeocodingClient,
    OpenMeteoWeatherClient,
)
from weather_extractor.infrastructure.outputs import CsvWeatherSink, MatplotlibChartRenderer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract Open-Meteo weather data, process with pandas, export CSV/chart/API."
    )
    _add_input_flags(parser)
    _add_output_and_server_flags(parser)
    return parser


def _add_input_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cities", type=str, default=None, help="Comma-separated city names.")
    parser.add_argument("--interactive", action="store_true", help="Prompt for city names.")
    parser.add_argument("--strict", action="store_true", help="Fail on any unknown city.")
    parser.add_argument(
        "--sort-by",
        type=str,
        default=SortField.TEMPERATURE_C.value,
        choices=[field.value for field in SortField],
        help="Column used to rank cities.",
    )
    parser.add_argument("--ascending", action="store_true", help="Sort ascending.")
    parser.add_argument("--min-temp", type=float, default=None, help="Min Temperature (C).")
    parser.add_argument("--max-temp", type=float, default=None, help="Max Temperature (C).")
    parser.add_argument("--max-humidity", type=float, default=None, help="Max Humidity (%%).")
    parser.add_argument("--limit", type=int, default=None, help="Max cities returned.")


def _add_output_and_server_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=str, default=None, help="Output CSV path.")
    parser.add_argument("--chart", type=str, default=None, help="Optional PNG chart path.")
    parser.add_argument("--json-logs", action="store_true", help="Emit structured JSON logs.")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI server.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="API bind address.")
    parser.add_argument("--port", type=int, default=8000, help="API listening port.")


def resolve_city_inputs(args: argparse.Namespace) -> list[str] | None:
    if args.cities:
        return [item.strip() for item in args.cities.split(",") if item.strip()]
    if args.interactive:
        raw = input("Enter comma-separated cities (blank for default 10 cities): ").strip()
        if raw:
            return [item.strip() for item in raw.split(",") if item.strip()]
    return None


def _run_cli(args: argparse.Namespace) -> int:
    settings = AppSettings.from_env()
    criteria = _build_criteria(args)
    city_names = resolve_city_inputs(args)
    output_csv = args.output or settings.output_csv_path
    return _execute_with_clients(settings, output_csv, city_names, criteria, args)


def _build_criteria(args: argparse.Namespace) -> WeatherFilterCriteria:
    return WeatherFilterCriteria(
        min_temp_c=args.min_temp,
        max_temp_c=args.max_temp,
        max_humidity_pct=args.max_humidity,
        sort_by=SortField(args.sort_by),
        ascending=args.ascending,
        limit=args.limit,
    )


def _execute_with_clients(
    settings: AppSettings,
    output_csv: str,
    city_names: list[str] | None,
    criteria: WeatherFilterCriteria,
    args: argparse.Namespace,
) -> int:
    with (
        OpenMeteoWeatherClient(
            base_url=settings.open_meteo_base_url,
            connect_timeout=settings.http_connect_timeout_seconds,
            read_timeout=settings.http_read_timeout_seconds,
            max_retries=settings.http_max_retries,
            batch_size=settings.http_batch_size,
        ) as weather_client,
        OpenMeteoGeocodingClient(
            geocoding_url=settings.open_meteo_geocoding_url,
            connect_timeout=settings.http_connect_timeout_seconds,
            read_timeout=settings.http_read_timeout_seconds,
            max_retries=settings.http_max_retries,
        ) as geocoding_client,
    ):
        use_case = RunWeatherPipelineUseCase(
            weather_provider=weather_client,
            geocoding_provider=geocoding_client,
            sink=CsvWeatherSink(),
            chart_renderer=MatplotlibChartRenderer(),
            cache=InMemoryTTLCache(settings.cache_ttl_seconds),
        )
        return _run_export(use_case, output_csv, city_names, criteria, args)


def _run_export(
    use_case: RunWeatherPipelineUseCase,
    output_csv: str,
    city_names: list[str] | None,
    criteria: WeatherFilterCriteria,
    args: argparse.Namespace,
) -> int:
    try:
        df, csv_path, chart_path = use_case.execute_and_export(
            output_csv_path=output_csv,
            city_names=city_names,
            criteria=criteria,
            output_chart_path=args.chart,
            strict=args.strict,
        )
    except WeatherExtractorError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    _print_summary(df, csv_path, chart_path)
    return 0


def _print_summary(df: object, csv_path: str, chart_path: str | None) -> None:
    print(df)
    print(f"\nExported CSV: {csv_path}")
    if chart_path:
        print(f"Exported Chart: {chart_path}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(json_format=args.json_logs)
    if args.serve:
        uvicorn.run("weather_extractor.infrastructure.api:app", host=args.host, port=args.port)
        return 0
    return _run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())

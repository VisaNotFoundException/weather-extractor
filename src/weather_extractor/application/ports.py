from __future__ import annotations

from typing import Protocol

import pandas as pd


class WeatherSinkPort(Protocol):
    """Application port for persisting processed tabular weather data."""

    def save_csv(self, df: pd.DataFrame, output_path: str) -> str: ...


class WeatherChartPort(Protocol):
    """Application port for rendering and persisting charts without global pyplot state."""

    def render_png(self, df: pd.DataFrame) -> bytes: ...

    def save_png(self, df: pd.DataFrame, output_path: str) -> str: ...

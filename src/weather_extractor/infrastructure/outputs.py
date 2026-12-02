from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _write_atomically(
    target_path: str, suffix: str, writer: Callable[[int], None]
) -> str:
    """Write to a temp file in the target directory and atomically replace on success."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_", suffix=suffix)
    try:
        writer(fd)
        os.replace(temp_name, target)
    except Exception:
        if os.path.exists(temp_name):
            os.remove(temp_name)
        raise
    return str(target)


class CsvWeatherSink:
    """Atomic UTF-8 CSV writer avoiding partial reads under concurrent access."""

    def save_csv(self, df: pd.DataFrame, output_path: str) -> str:
        def write_csv(fd: int) -> None:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                df.to_csv(handle, index=False)

        return _write_atomically(output_path, ".csv", write_csv)


class MatplotlibChartRenderer:
    """Thread-safe PNG renderer using pure OO Figure + FigureCanvasAgg (no pyplot/seaborn)."""

    def render_png(self, df: pd.DataFrame) -> bytes:
        # Build an isolated Figure + Agg canvas per call to avoid global pyplot state.
        fig = Figure(figsize=(10, 6), dpi=120)
        canvas = FigureCanvasAgg(fig)
        self._draw_temperature_bar_chart(fig, df)
        return self._export_png_bytes(fig, canvas)

    def save_png(self, df: pd.DataFrame, output_path: str) -> str:
        png_bytes = self.render_png(df)

        def write_png(fd: int) -> None:
            with os.fdopen(fd, "wb") as handle:
                handle.write(png_bytes)

        return _write_atomically(output_path, ".png", write_png)

    @staticmethod
    def _draw_temperature_bar_chart(fig: Figure, df: pd.DataFrame) -> None:
        # Preserve caller-supplied ranking order (inverted so top-ranked city appears at top).
        ordered = df.iloc[::-1]
        cities = ordered["City"].tolist()
        temps: list[float] = ordered["Temperature (C)"].astype(float).tolist()
        colors = MatplotlibChartRenderer._temperature_colors(temps)

        ax = fig.add_subplot(111)
        ax.barh(cities, temps, color=colors)
        ax.set_title("Current Temperature by City (°C)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("City")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()

    @staticmethod
    def _temperature_colors(temps: Sequence[float]) -> list[tuple[float, float, float, float]]:
        cmap = matplotlib.colormaps["coolwarm"]
        if not temps:
            return []
        min_t, max_t = min(temps), max(temps)
        span = max(max_t - min_t, 1e-6)
        return [cmap((val - min_t) / span) for val in temps]

    @staticmethod
    def _export_png_bytes(fig: Figure, canvas: FigureCanvasAgg) -> bytes:
        buffer = io.BytesIO()
        canvas.print_png(buffer)  # type: ignore[no-untyped-call]
        fig.clear()
        return buffer.getvalue()

# Weather Extractor

Weather data collection and processing service built around the [Open-Meteo API](https://open-meteo.com/en/docs). Fetches current weather metrics (`temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`), normalizes units with vectorized `pandas` operations, exports `weather_data.csv`, renders comparison charts with `matplotlib`, and exposes an interactive OpenAPI 3.1 HTTP service via FastAPI.

---

## Architecture & Engineering Choices

- **Layered Hexagonal Design:** `domain` holds pure value objects, catalog defaults, and `Protocol` ports; `application` runs vectorized `pandas` transforms and caching/ranking orchestration without touching HTTP or disk; `infrastructure` provides resilient `requests` adapters, bounded TTL caching, atomic file sinks, and FastAPI routes.
- **Network Efficiency (`ceil(N / batch_size)` HTTP calls):** Open-Meteo supports comma-separated coordinate batching on `/v1/forecast`, allowing all 10 cities to be fetched in a single HTTP request, with explicit `wind_speed_unit=ms` and `Retry` exponential backoff (`429`, `5xx`).
- **Thread Safety & Lifecycle:** `requests.Session` is isolated per worker thread via `threading.local()` and closed deterministically through FastAPI `lifespan` / context managers. Charts use per-request `Figure` + `FigureCanvasAgg` without `pyplot` global state.
- **Data Freshness & Accuracy:** Unit conversions (`°C -> °F`, `m/s -> mph`) are computed from raw upstream floats before display rounding, and `current.time` is surfaced via `X-Data-Observed-At` and `X-Cache` headers.
- **Deterministic Top-K Ranking:** `nlargest`/`nsmallest(..., keep="all")` preserves tie candidates before breaking ties deterministically by `City`.

---

## Setup

Requires **Python 3.12+**.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

---

## CLI Usage

**macOS / Linux:**
```bash
# Default 10-city batch -> writes weather_data.csv (ranked by Temperature (C) desc)
python main.py

# Custom cities via Open-Meteo Geocoding API + PNG bar chart
python main.py --cities "Buenos Aires,Madrid,Tokyo,London" --chart weather_chart.png

# Filter, sort, and fail fast if any city cannot be resolved
python main.py --min-temp 10 --max-temp 35 --max-humidity 80 --sort-by "Humidity (%)" --ascending --strict

# Interactive city prompt or structured JSON logs
python main.py --interactive --json-logs
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --cities "Buenos Aires,Madrid,Tokyo,London" --chart weather_chart.png
.\.venv\Scripts\python.exe main.py --min-temp 10 --max-temp 35 --max-humidity 80 --sort-by "Humidity (%)" --ascending --strict
.\.venv\Scripts\python.exe main.py --interactive --json-logs
```

---

## HTTP API & OpenAPI Docs

Start the server (`python main.py --serve --port 8000` on macOS/Linux, or `.\.venv\Scripts\python.exe main.py --serve --port 8000` on Windows).

Interactive documentation (auto-generated OpenAPI 3.1):
- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc
- **OpenAPI Schema:** http://127.0.0.1:8000/openapi.json

### Quick Verification

**macOS / Linux:**
```bash
uvicorn weather_extractor.infrastructure.api:app --host 127.0.0.1 --port 18081 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true' EXIT
sleep 3
curl -i -sS http://127.0.0.1:18081/health
curl -i -sS "http://127.0.0.1:18081/weather?limit=2"
curl -i -sS "http://127.0.0.1:18081/weather/csv?limit=2"
curl -sS -o /dev/null -w "%{http_code} %{content_type} %{size_download}\n" "http://127.0.0.1:18081/weather/chart?sort_by=Humidity%20(%25)&ascending=true&limit=5"
```

**Windows (PowerShell):**
```powershell
$srv = Start-Process -FilePath .\.venv\Scripts\uvicorn.exe -ArgumentList 'weather_extractor.infrastructure.api:app','--host','127.0.0.1','--port','18081' -PassThru -WindowStyle Hidden
try {
    Start-Sleep -Seconds 3
    curl.exe -i -sS http://127.0.0.1:18081/health
    curl.exe -i -sS 'http://127.0.0.1:18081/weather?limit=2'
    curl.exe -i -sS 'http://127.0.0.1:18081/weather/csv?limit=2'
    curl.exe -sS -o NUL -w '%{http_code} %{content_type} %{size_download}' 'http://127.0.0.1:18081/weather/chart?sort_by=Humidity%20(%25)&ascending=true&limit=5'
} finally {
    if ($srv -and !$srv.HasExited) { Stop-Process -Id $srv.Id -Force }
}
```

---

## Quality Checks & Tests

**macOS / Linux (with `.venv` activated):**
```bash
lint-imports
ruff check .
mypy src tests
pytest --cov=weather_extractor --cov-report=term-missing
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\lint-imports.exe
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\mypy.exe src tests
.\.venv\Scripts\pytest.exe --cov=weather_extractor --cov-report=term-missing
```

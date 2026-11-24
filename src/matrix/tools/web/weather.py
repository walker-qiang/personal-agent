"""Weather tool backed by Open-Meteo (free, no API key)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import errno
import http.client
import json
import logging
import math
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ..base import ToolDefinition, tool_error

tool_definition = ToolDefinition(
    name="weather",
    description="查询指定城市天气（实时 + 未来几天预报）。用于：用户问「今天天气」「明天会下雨吗」「某地多少度」等。城市名支持中英文。",
    capabilities=["weather"],
    input_schema={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称，英文（如 Shenzhen、Beijing）或中文（如 深圳、北京）均可",
            },
            "days": {
                "type": "integer",
                "description": "预报天数，默认 1（仅今天），最大 3",
                "default": 1,
            },
        },
        "required": ["city"],
    },
    handler=None,
    policy_class="external_read",
)

_logger = logging.getLogger(__name__)
_REQUEST_BUDGET_SECONDS = 8.0
_ATTEMPT_TIMEOUT_SECONDS = 3.0
_MAX_RESPONSE_BYTES = 256 * 1024
_RETRYABLE_HTTP = frozenset({408, 429, 500, 502, 503, 504})

_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def weather(city: str, days: int = 1) -> dict[str, Any]:
    """Query current weather and daily forecasts for a city."""
    days = min(max(days, 1), 3)
    budget = _RequestBudget(time.monotonic() + _REQUEST_BUDGET_SECONDS)

    try:
        latitude, longitude = _resolve_city(city, budget)
        data = _fetch_json(
            _FORECAST_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": ",".join(
                    [
                        "temperature_2m",
                        "relative_humidity_2m",
                        "apparent_temperature",
                        "weather_code",
                        "wind_speed_10m",
                    ]
                ),
                "daily": "weather_code,temperature_2m_max,temperature_2m_min",
                "timezone": "auto",
                "forecast_days": days,
            },
            budget, "forecast",
        )
        _validate_forecast(data, days)
    except _WeatherFailure as error:
        _logger.warning("weather failed stage=%s category=%s exception_type=%s http_status=%s",
                        error.stage, error.category, error.exception_type, error.http_status)
        explanations = {
            "timeout": ("天气服务请求超时", "请检查网络连接，稍后重新加载。"),
            "network": ("无法连接天气服务", "请检查网络、代理或证书设置，稍后重新加载。"),
            "http": ("天气服务暂未提供有效响应", "请稍后重新加载；持续失败时检查天气服务状态。"),
            "city_not_found": ("未找到该城市", "请确认城市名称，或尝试英文城市名。"),
            "invalid_response": ("天气服务返回的数据不完整或格式异常", "请稍后重新加载，勿将缺失字段视为有效天气。"),
        }
        reason, suggestion = explanations[error.category]
        context: dict[str, Any] = {"stage": error.stage, "category": error.category,
                                   "exception_type": error.exception_type}
        if error.http_status is not None:
            context["http_status"] = error.http_status
        return tool_error("weather_get_current", "获取天气", reason, suggestion, context)

    current = data.get("current") or {}
    daily = data.get("daily") or {}
    daily_dates = daily.get("time") or []
    daily_codes = daily.get("weather_code") or []
    daily_max = daily.get("temperature_2m_max") or []
    daily_min = daily.get("temperature_2m_min") or []

    result = {
        "city": city,
        "current": {
            "temp_c": _format_number(current.get("temperature_2m")),
            "weather": _weather_label(current.get("weather_code")),
            "humidity": _format_number(current.get("relative_humidity_2m")),
            "wind_speed_kmh": _format_number(current.get("wind_speed_10m")),
            "feels_like_c": _format_number(current.get("apparent_temperature")),
        },
        "forecast": [],
    }

    for index, date in enumerate(daily_dates[:days]):
        result["forecast"].append({
            "date": date,
            "max_temp_c": _format_number(_at(daily_max, index)),
            "min_temp_c": _format_number(_at(daily_min, index)),
            "weather": _weather_label(_at(daily_codes, index)),
        })

    return result


class _WeatherFailure(Exception):
    def __init__(self, category: str, stage: str, exception_type: str,
                 http_status: int | None = None, retryable: bool = False):
        super().__init__(category)
        self.category = category
        self.stage = stage
        self.exception_type = exception_type
        self.http_status = http_status
        self.retryable = retryable


@dataclass
class _RequestBudget:
    deadline: float
    retries_remaining: int = 1

    def remaining(self, stage: str) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise _WeatherFailure("timeout", stage, "BudgetExceeded")
        return remaining


def _network_failure(error: Exception, stage: str) -> _WeatherFailure:
    if isinstance(error, urllib.error.HTTPError):
        return _WeatherFailure("http", stage, type(error).__name__, error.code,
                               error.code in _RETRYABLE_HTTP)
    if isinstance(error, http.client.HTTPException):
        return _WeatherFailure("network", stage, type(error).__name__,
                               retryable=isinstance(error, http.client.IncompleteRead))
    cause = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(cause, (TimeoutError, socket.timeout)):
        return _WeatherFailure("timeout", stage, type(cause).__name__, retryable=True)
    temporary_codes = {errno.EAGAIN, errno.ECONNRESET, errno.ECONNREFUSED, errno.ETIMEDOUT,
                       errno.ENETUNREACH, errno.EHOSTUNREACH, socket.EAI_AGAIN}
    retryable = not isinstance(cause, ssl.SSLError) and (
        isinstance(cause, ConnectionError) or getattr(cause, "errno", None) in temporary_codes)
    return _WeatherFailure("network", stage, type(cause).__name__, retryable=retryable)


def _fetch_json(base_url: str, params: dict[str, Any], budget: _RequestBudget,
                stage: str) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{base_url}?{query}",
        headers={"User-Agent": _UA, "Accept-Language": "zh-CN,zh"},
    )
    while True:
        try:
            timeout = min(_ATTEMPT_TIMEOUT_SECONDS, budget.remaining(stage))
            with urllib.request.urlopen(request, timeout=timeout) as response:
                # Bound memory and check the common deadline between chunks.
                # urllib socket timeouts do not bound OS DNS resolution; the
                # caller's API deadline remains the final wall-clock guard.
                chunks: list[bytes] = []
                size = 0
                while True:
                    remaining = budget.remaining(stage)
                    # urllib exposes no public response timeout setter. Its
                    # HTTP(S)Response keeps the existing socket here; adjust
                    # it before each read so a late chunk cannot reset 3s.
                    connection = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
                    if connection is not None:
                        connection.settimeout(min(_ATTEMPT_TIMEOUT_SECONDS, remaining))
                    chunk = response.read1(min(16384, _MAX_RESPONSE_BYTES + 1 - size))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > _MAX_RESPONSE_BYTES:
                        raise _WeatherFailure("invalid_response", stage, "ResponseTooLarge")
                budget.remaining(stage)
            try:
                data = json.loads(b"".join(chunks).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
                raise _WeatherFailure("invalid_response", stage, type(error).__name__) from None
            if not isinstance(data, dict) or data.get("error"):
                raise _WeatherFailure("invalid_response", stage, "InvalidPayload")
            return data
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            failure = _network_failure(error, stage)
            if isinstance(error, urllib.error.HTTPError):
                error.close()
        if not failure.retryable or budget.retries_remaining == 0:
            raise failure from None
        # Retry allowance is shared by geocoding and forecast, not reset per URL.
        if budget.remaining(stage) <= 0.2:
            raise failure from None
        budget.retries_remaining -= 1
        time.sleep(0.15)


def _resolve_city(city: str, budget: _RequestBudget) -> tuple[float, float]:
    aliases = {
        "深圳": (22.5431, 114.0579),
        "shenzhen": (22.5431, 114.0579),
        "北京": (39.9042, 116.4074),
        "beijing": (39.9042, 116.4074),
        "上海": (31.2304, 121.4737),
        "shanghai": (31.2304, 121.4737),
        "广州": (23.1291, 113.2644),
        "guangzhou": (23.1291, 113.2644),
    }
    normalized = city.strip().lower()
    if not normalized:
        raise _WeatherFailure("city_not_found", "geocoding", "EmptyCity")
    if normalized in aliases:
        return aliases[normalized]

    data = _fetch_json(
        _GEOCODING_URL,
        {"name": city, "count": 1, "language": "zh", "format": "json"},
        budget, "geocoding",
    )
    locations = data.get("results")
    if locations is None or locations == []:
        raise _WeatherFailure("city_not_found", "geocoding", "CityNotFound")
    try:
        if not isinstance(locations, list) or not isinstance(locations[0], dict):
            raise ValueError
        latitude = _number(locations[0]["latitude"])
        longitude = _number(locations[0]["longitude"])
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        raise _WeatherFailure("invalid_response", "geocoding", "InvalidCoordinates") from None
    return latitude, longitude


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError
    result = float(value)
    if not math.isfinite(result):
        raise ValueError
    return result


def _validate_forecast(data: dict[str, Any], days: int) -> None:
    try:
        current, daily = data["current"], data["daily"]
        if not isinstance(current, dict) or not isinstance(daily, dict):
            raise ValueError
        for field in ("temperature_2m", "relative_humidity_2m", "apparent_temperature",
                      "weather_code", "wind_speed_10m"):
            _number(current[field])
        for field in ("time", "weather_code", "temperature_2m_max", "temperature_2m_min"):
            if not isinstance(daily[field], list) or len(daily[field]) < days:
                raise ValueError
        for index in range(days):
            date.fromisoformat(daily["time"][index])
            for field in ("weather_code", "temperature_2m_max", "temperature_2m_min"):
                _number(daily[field][index])
    except (KeyError, TypeError, ValueError, OverflowError):
        raise _WeatherFailure("invalid_response", "forecast", "MissingOrInvalidWeatherFields") from None


def _at(values: list[Any], index: int) -> Any:
    return values[index] if index < len(values) else None


def _format_number(value: Any) -> str:
    try:
        return str(round(float(value)))
    except (TypeError, ValueError):
        return "?"


def _weather_label(code: Any) -> str:
    try:
        weather_code = int(code)
    except (TypeError, ValueError):
        return "未知"

    if weather_code == 0:
        return "晴"
    if weather_code == 1:
        return "晴"
    if weather_code == 2:
        return "多云"
    if weather_code == 3:
        return "阴天"
    if weather_code in (45, 48):
        return "雾"
    if weather_code in (51, 53, 55, 56, 57, 61, 66, 80):
        return "小雨"
    if weather_code in (63, 81):
        return "中雨"
    if weather_code in (65, 67, 82):
        return "大雨"
    if weather_code in (71, 73, 75, 77, 85, 86):
        return "下雪"
    if weather_code in (95, 96, 99):
        return "雷阵雨"
    return "未知"

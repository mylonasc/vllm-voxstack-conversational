"""Minimal Prometheus text-format parser and vLLM metric summariser.

The admin service deliberately avoids a ``prometheus_client`` dependency: vLLM
already exposes a Prometheus endpoint, and the values we need are simple
counters and gauges.  The parser is intentionally forgiving and ignores any
line it does not understand.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_SAMPLE_RE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)"
    r"(?:\{(?P<labels>.*)\})?"
    r"\s+(?P<value>\S+)(?:\s+\S+)?$"
)


@dataclass(frozen=True)
class Sample:
    name: str
    labels: dict[str, str]
    value: float


def _split_label_pairs(raw: str) -> list[str]:
    """Split ``a="1",b="2"`` without breaking on commas inside quotes."""

    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for char in raw:
        if escaped:
            buf.append(char)
            escaped = False
        elif char == "\\":
            buf.append(char)
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
            buf.append(char)
        elif char == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(char)
    if buf:
        parts.append("".join(buf))
    return parts


def _label_value(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        raw = raw[1:-1]
    return (
        raw.replace("\\\\", "\\")
        .replace('\\"', '"')
        .replace("\\n", "\n")
    )


def parse_prometheus(text: str) -> list[Sample]:
    """Parse a Prometheus exposition payload into samples.

    Comments, blank lines, malformed lines, and non-finite values are skipped.
    """

    samples: list[Sample] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue

        labels: dict[str, str] = {}
        raw_labels = match.group("labels")
        if raw_labels:
            for pair in _split_label_pairs(raw_labels):
                key, separator, raw_value = pair.partition("=")
                if not separator:
                    continue
                labels[key.strip()] = _label_value(raw_value)

        samples.append(Sample(match.group("name"), labels, value))
    return samples


def _sum(
    samples: list[Sample],
    name: str,
    where: Callable[[Sample], bool] | None = None,
) -> float | None:
    total = 0.0
    found = False
    for sample in samples:
        if sample.name != name:
            continue
        if where is not None and not where(sample):
            continue
        total += sample.value
        found = True
    return total if found else None


def _first_label(samples: list[Sample], label: str) -> str | None:
    for sample in samples:
        value = sample.labels.get(label)
        if value:
            return value
    return None


def _max(samples: list[Sample], name: str) -> float | None:
    values = [sample.value for sample in samples if sample.name == name]
    return max(values) if values else None


def _average_from_histogram(
    samples: list[Sample],
    base: str,
    *,
    scale: float = 1.0,
) -> float | None:
    count = _sum(samples, f"{base}_count")
    total = _sum(samples, f"{base}_sum")
    if count is None or total is None or count <= 0:
        return None
    return round(total / count * scale, 3)


def _cache_info(samples: list[Sample]) -> dict[str, Any] | None:
    for sample in samples:
        if sample.name != "vllm:cache_config_info":
            continue
        wanted = (
            "block_size",
            "gpu_memory_utilization",
            "kv_cache_memory_bytes",
            "kv_cache_size_tokens",
            "num_gpu_blocks",
            "cache_dtype",
            "enable_prefix_caching",
            "sliding_window",
        )
        info: dict[str, Any] = {}
        for key in wanted:
            value = sample.labels.get(key)
            if value is None or value in {"None", ""}:
                continue
            info[key] = _coerce(value)
        return info
    return None


def _coerce(value: str) -> Any:
    if value in {"True", "true"}:
        return True
    if value in {"False", "false"}:
        return False
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() else number


def _sleep_state(samples: list[Sample]) -> str | None:
    for sample in samples:
        if sample.name == "vllm:engine_sleep_state" and sample.value > 0:
            return sample.labels.get("sleep_state")
    return None


def summarize_metrics(text: str) -> dict[str, Any]:
    """Return the subset of vLLM metrics shown by the dashboard."""

    samples = parse_prometheus(text)
    if not samples:
        return {"available": False}

    running = _sum(samples, "vllm:num_requests_running") or 0.0
    waiting = _sum(samples, "vllm:num_requests_waiting") or 0.0
    kv_usage = _max(samples, "vllm:kv_cache_usage_perc")
    prompt_tokens = _sum(samples, "vllm:prompt_tokens_total")
    generation_tokens = _sum(samples, "vllm:generation_tokens_total")
    request_success = _sum(samples, "vllm:request_success_total")
    websocket_active = _sum(samples, "vllm:websocket_connections_active")
    websocket_total = _sum(samples, "vllm:websocket_connections_total")

    iteration_count = _sum(samples, "vllm:iteration_tokens_total_count")
    iteration_sum = _sum(samples, "vllm:iteration_tokens_total_sum")
    iteration_avg = (
        round(iteration_sum / iteration_count, 3)
        if iteration_count and iteration_sum is not None
        else None
    )

    engines = sorted(
        {
            sample.labels["engine"]
            for sample in samples
            if sample.labels.get("engine")
        }
    )

    return {
        "available": True,
        "models": sorted(
            {
                sample.labels["model_name"]
                for sample in samples
                if sample.labels.get("model_name")
            }
        ),
        "engines": engines,
        "requests_running": int(running),
        "requests_waiting": int(waiting),
        "kv_cache_usage_perc": round(kv_usage, 4) if kv_usage is not None else None,
        "prompt_tokens_total": int(prompt_tokens) if prompt_tokens is not None else None,
        "generation_tokens_total": (
            int(generation_tokens) if generation_tokens is not None else None
        ),
        "request_success_total": (
            int(request_success) if request_success is not None else None
        ),
        "websocket_connections_active": (
            int(websocket_active) if websocket_active is not None else None
        ),
        "websocket_connections_total": (
            int(websocket_total) if websocket_total is not None else None
        ),
        "sleep_state": _sleep_state(samples),
        "time_to_first_token_ms_avg": _average_from_histogram(
            samples, "vllm:time_to_first_token_seconds", scale=1000.0
        ),
        "e2e_latency_ms_avg": _average_from_histogram(
            samples, "vllm:e2e_request_latency_seconds", scale=1000.0
        ),
        "iteration_tokens_avg": iteration_avg,
        "cache": _cache_info(samples),
        "scraped_at": time.time(),
    }

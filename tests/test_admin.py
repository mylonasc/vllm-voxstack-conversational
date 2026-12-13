"""Tests for the lightweight admin service.

A small threaded HTTP server stands in for the supervisor and vLLM, so the tests
exercise the real aggregation, authentication and control-forwarding paths
without a GPU.
"""

from __future__ import annotations

import json
import shlex
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient

from apps.admin.config import AdminSettings
from apps.admin.main import create_app
from apps.admin.metrics import parse_prometheus, summarize_metrics

VOXTRAL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
QWEN_TTS_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"

METRICS = """\
# HELP vllm:num_requests_running Number of requests running.
vllm:num_requests_running{engine="0",model_name="org/model-a"} 2.0
vllm:num_requests_waiting{engine="0",model_name="org/model-a"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="org/model-a"} 0.25
vllm:prompt_tokens_total{engine="0",model_name="org/model-a"} 100
vllm:generation_tokens_total{engine="0",model_name="org/model-a"} 50
vllm:request_success_total{engine="0",model_name="org/model-a",finished_reason="stop"} 7
vllm:websocket_connections_active 1
vllm:websocket_connections_total 3
vllm:time_to_first_token_seconds_count{engine="0",model_name="org/model-a"} 4
vllm:time_to_first_token_seconds_sum{engine="0",model_name="org/model-a"} 0.8
vllm:e2e_request_latency_seconds_count{engine="0",model_name="org/model-a"} 2
vllm:e2e_request_latency_seconds_sum{engine="0",model_name="org/model-a"} 3.0
vllm:iteration_tokens_total_count{engine="0",model_name="org/model-a"} 10
vllm:iteration_tokens_total_sum{engine="0",model_name="org/model-a"} 100
vllm:cache_config_info{engine="0",model_name="org/model-a",block_size="16",gpu_memory_utilization="0.9",kv_cache_memory_bytes="1024",kv_cache_size_tokens="64",num_gpu_blocks="64",cache_dtype="auto",enable_prefix_caching="True",sliding_window="None"} 1
vllm:engine_sleep_state{engine="0",model_name="org/model-a",sleep_state="awake"} 1
vllm:engine_sleep_state{engine="0",model_name="org/model-a",sleep_state="weights_offloaded"} 0
"""


# ---------------------------------------------------------------------------
# Fake supervisor + vLLM
# ---------------------------------------------------------------------------
class FakeState:
    def __init__(self) -> None:
        self.status = {
            "phase": "ready",
            "model": "org/model-a",
            "pid": 123,
            "uptime_seconds": 42.5,
            "last_error": None,
            "gpu": {
                "name": "Fake GPU",
                "memory_used_mib": 1000,
                "memory_total_mib": 24000,
                "utilization_percent": 10,
                "temperature_c": 40,
            },
        }
        self.status_code = 200
        self.models = ["org/model-a"]
        self.metrics = METRICS
        self.logs = ["line1", "line2"]
        self.calls: list[tuple[str, str]] = []
        self.loads: list[dict[str, object]] = []
        self.control_status = 202
        self.supervisor_keys: list[str | None] = []
        self.gateway_keys: list[str | None] = []
        self.inventory: object = {"object": "list", "managed": True, "data": []}
        self.inventory_status = 200


class _Handler(BaseHTTPRequestHandler):
    server_version = "FakeUpstream/1.0"

    @property
    def state(self) -> FakeState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        self.state.calls.append(("GET", path))
        if path == "/status":
            self.state.supervisor_keys.append(self.headers.get("X-Admin-Key"))
            self._send_json(self.state.status_code, self.state.status)
        elif path == "/engines":
            self.state.gateway_keys.append(self.headers.get("Authorization"))
            self._send_json(self.state.inventory_status, self.state.inventory)
        elif path == "/logs":
            self._send_json(200, {"lines": self.state.logs})
        elif path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": model} for model in self.state.models],
                },
            )
        elif path == "/metrics":
            body = self.state.metrics.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json(404, {"detail": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or 0)
        payload = json.loads(self.rfile.read(length)) if length else {}
        self.state.calls.append(("POST", path))
        if path == "/load":
            self.state.loads.append(payload)
            self._send_json(
                self.state.control_status,
                {"phase": "starting", "model": payload.get("model")},
            )
        elif path in {"/unload", "/restart"}:
            phase = "stopped" if path == "/unload" else "starting"
            self._send_json(self.state.control_status, {"phase": phase})
        else:
            self._send_json(404, {"detail": "not found"})


@contextmanager
def fake_upstream() -> Iterator[tuple[FakeState, str]]:
    state = FakeState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def upstream() -> Iterator[tuple[FakeState, str]]:
    with fake_upstream() as value:
        yield value


def make_admin(url: str, **overrides: object) -> AdminSettings:
    values: dict[str, object] = {
        "_env_file": None,
        "supervisor_url": url,
        "supervisor_tts_url": url,
        "vllm_url": url,
        "vllm_tts_url": url,
        "request_timeout": 5.0,
        "control_timeout": 5.0,
        "logs_default_lines": 200,
    }
    values.update(overrides)
    return AdminSettings(**values)  # type: ignore[arg-type]


def make_single_engine_admin(url: str, **overrides: object) -> AdminSettings:
    return make_admin(
        url,
        supervisor_tts_url=None,
        vllm_tts_url=None,
        **overrides,
    )


# ---------------------------------------------------------------------------
# Metrics parser
# ---------------------------------------------------------------------------
def test_parse_prometheus_handles_labels_and_malformed_lines() -> None:
    samples = parse_prometheus(
        "\n".join(
            [
                "# a comment",
                'metric{label="a,b",text="say \\"hi\\""} 1.5',
                "not a sample",
                "missing_value{}",
                "infinite NaN",
                "plain 2",
            ]
        )
    )
    assert len(samples) == 2
    first, second = samples
    assert first.name == "metric"
    assert first.labels == {"label": "a,b", "text": 'say "hi"'}
    assert first.value == 1.5
    assert second.name == "plain"
    assert second.value == 2.0


def test_summarize_metrics() -> None:
    summary = summarize_metrics(METRICS)
    assert summary["available"] is True
    assert summary["models"] == ["org/model-a"]
    assert summary["engines"] == ["0"]
    assert summary["requests_running"] == 2
    assert summary["requests_waiting"] == 1
    assert summary["kv_cache_usage_perc"] == 0.25
    assert summary["prompt_tokens_total"] == 100
    assert summary["generation_tokens_total"] == 50
    assert summary["request_success_total"] == 7
    assert summary["websocket_connections_active"] == 1
    assert summary["websocket_connections_total"] == 3
    assert summary["sleep_state"] == "awake"
    assert summary["time_to_first_token_ms_avg"] == 200.0
    assert summary["e2e_latency_ms_avg"] == 1500.0
    assert summary["iteration_tokens_avg"] == 10.0
    assert summary["cache"] == {
        "block_size": 16,
        "gpu_memory_utilization": 0.9,
        "kv_cache_memory_bytes": 1024,
        "kv_cache_size_tokens": 64,
        "num_gpu_blocks": 64,
        "cache_dtype": "auto",
        "enable_prefix_caching": True,
    }


def test_summarize_metrics_without_samples() -> None:
    assert summarize_metrics("# only comments\n") == {"available": False}


# ---------------------------------------------------------------------------
# Status aggregation
# ---------------------------------------------------------------------------
def test_status_aggregates_supervisor_and_vllm(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.get("/api/status")

    assert response.status_code == 200
    body = response.json()
    assert body["active_model"] == "org/model-a"
    assert body["supervisor"]["reachable"] is True
    assert body["supervisor"]["phase"] == "ready"
    assert body["supervisor"]["gpu"]["memory_used_mib"] == 1000
    assert body["vllm"]["reachable"] is True
    assert body["vllm"]["models"] == ["org/model-a"]
    assert body["vllm"]["metrics"]["requests_running"] == 2
    # The TTS engine points at the same fake upstream here.
    assert body["tts_configured"] is True
    assert body["active_model_tts"] == "org/model-a"
    assert body["supervisor_tts"]["reachable"] is True


def test_status_without_tts_engine(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_single_engine_admin(url))) as client:
        body = client.get("/api/status").json()

    assert body["tts_configured"] is False
    assert body["active_model_tts"] is None
    assert body["supervisor_tts"] == {"configured": False}


def test_control_routes_by_engine() -> None:
    with fake_upstream() as (stt_state, stt_url), fake_upstream() as (
        tts_state,
        tts_url,
    ):
        admin = make_admin(
            stt_url, supervisor_tts_url=tts_url, vllm_tts_url=tts_url
        )
        with TestClient(create_app(admin)) as client:
            assert (
                client.post(
                    "/api/models/load",
                    json={"model": QWEN_TTS_ID, "engine": "tts"},
                ).status_code
                == 202
            )
            assert (
                client.post(
                    "/api/models/unload", json={"engine": "tts"}
                ).status_code
                == 202
            )
            assert (
                client.post(
                    "/api/models/restart", json={"engine": "tts"}
                ).status_code
                == 202
            )
            assert (
                client.post(
                    "/api/models/load", json={"model": VOXTRAL_ID}
                ).status_code
                == 202
            )
            assert client.get("/api/logs?engine=tts&lines=5").status_code == 200

    # TTS calls reached only the TTS supervisor, without the routing key.
    assert tts_state.loads == [{"model": QWEN_TTS_ID, "model_family": "qwen3-tts"}]
    assert ("POST", "/load") in tts_state.calls
    assert ("POST", "/unload") in tts_state.calls
    assert ("POST", "/restart") in tts_state.calls
    assert ("GET", "/logs") in tts_state.calls
    assert stt_state.loads == [{"model": VOXTRAL_ID, "model_family": "voxtral"}]
    assert ("POST", "/load") in stt_state.calls
    assert ("POST", "/unload") not in stt_state.calls


def test_tts_control_without_engine_is_rejected(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_single_engine_admin(url))) as client:
        assert (
            client.post(
                "/api/models/load", json={"model": QWEN_TTS_ID, "engine": "tts"}
            ).status_code
            == 400
        )


def test_status_tolerates_supervisor_failure(upstream) -> None:
    state, url = upstream
    state.status_code = 503
    with TestClient(create_app(make_admin(url))) as client:
        response = client.get("/api/status")

    body = response.json()
    assert response.status_code == 200
    assert body["supervisor"]["reachable"] is False
    assert body["supervisor"]["status_code"] == 503
    # vLLM is still reachable, so the dashboard can show engine metrics.
    assert body["vllm"]["reachable"] is True
    assert body["active_model"] == "org/model-a"


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def test_admin_auth_is_optional(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        assert client.get("/api/status").status_code == 200


def test_admin_auth_enforced_for_api_routes(upstream) -> None:
    _, url = upstream
    admin = make_admin(url, admin_api_key="sekret")
    with TestClient(create_app(admin)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/info").json()["auth_required"] is True
        assert client.get("/api/status").status_code == 401
        assert (
            client.get("/api/status", headers={"X-Admin-Key": "wrong"}).status_code
            == 401
        )
        assert (
            client.get("/api/status", headers={"X-Admin-Key": "sekret"}).status_code
            == 200
        )
        assert (
            client.get(
                "/api/status", headers={"Authorization": "Bearer sekret"}
            ).status_code
            == 200
        )


def test_supervisor_key_is_forwarded(upstream) -> None:
    state, url = upstream
    admin = make_admin(url, supervisor_api_key="super-secret")
    with TestClient(create_app(admin)) as client:
        assert client.get("/api/status").status_code == 200

    assert state.supervisor_keys[-1] == "super-secret"


# ---------------------------------------------------------------------------
# Catalog, logs and control
# ---------------------------------------------------------------------------
def test_info_lists_public_links(upstream) -> None:
    _, url = upstream
    settings = make_admin(
        url,
        gateway_public_url="http://example.com:8100/",
        agent_public_url="http://example.com:8103/",
        demos_public_url="http://example.com:5173/",
    )
    with TestClient(create_app(settings)) as client:
        payload = client.get("/api/info").json()

    assert payload["links"] == {
        "gateway_docs": "http://example.com:8100/docs",
        "gateway_health": "http://example.com:8100/health",
        "agent_health": "http://example.com:8103/health",
        "agent_pipeline": "http://example.com:5173/agent.html",
        "stt_demo": "http://example.com:5173/index.html",
        "tts_demo": "http://example.com:5173/tts.html",
    }


def test_info_omits_demo_links_when_unset(upstream) -> None:
    _, url = upstream
    settings = make_admin(url, demos_public_url=None)
    with TestClient(create_app(settings)) as client:
        payload = client.get("/api/info").json()

    assert payload["links"] == {
        "gateway_docs": "http://127.0.0.1:8100/docs",
        "gateway_health": "http://127.0.0.1:8100/health",
        "agent_health": "http://127.0.0.1:8103/health",
    }


def test_catalog_marks_gateway_compatibility(upstream) -> None:
    from factory.catalog import list_models

    _, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        payload = client.get("/api/catalog").json()

    models = {model["id"]: model for model in payload["models"]}
    assert models["mistralai/Voxtral-Mini-4B-Realtime-2602"]["gateway_compatible"]
    assert not models["mistralai/Voxtral-Mini-3B-2507"]["gateway_compatible"]
    assert models["Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"]["gateway_compatible"]
    assert models["Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"]["tts"]
    assert models["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"]["gateway_compatible"]
    assert models["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"]["family"] == "qwen3-tts"
    assert set(models) == {item.id for item in list_models() if item.role in {"stt", "tts"}}
    assert models[VOXTRAL_ID]["supervisor_loadable"] is True
    assert models["mistralai/Voxtral-4B-TTS-2603"]["supervisor_loadable"] is False
    libra = models["Ekam/Libra-TTS"]
    assert libra["gateway_compatible"] is True and libra["supervisor_loadable"] is False
    assert libra["factory_host_port"] == 8005


def test_status_reads_gateway_inventory_with_separate_credentials(upstream) -> None:
    state, url = upstream
    ready = {"id": "libra-tts", "role": "tts", "runtime": "custom-harness", "status": "ready",
             "model": "Ekam/Libra-TTS", "configured_model": "Ekam/Libra-TTS", "default": True}
    mismatch = {"id": "qwen3-asr", "role": "stt", "runtime": "custom-harness", "status": "model_mismatch",
                "model": "Qwen/Qwen3-ASR-1.7B-hf", "configured_model": "Qwen/Qwen3-ASR-0.6B-hf",
                "status_detail": "The configured model is missing."}
    state.inventory = {"data": [{**ready, "base_url": "http://private-engine:8005"}, mismatch], "managed": True}
    settings = make_admin(url, gateway_inventory_url=url + "/", gateway_inventory_api_key="gateway-key",
                          admin_api_key="admin-key")
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/status", headers={"X-Admin-Key": "admin-key"})
    assert response.status_code == 200
    body = response.json()
    assert body["gateway"] == {"configured": True, "reachable": True, "managed": True, "engines": [ready, mismatch]}
    assert state.gateway_keys == ["Bearer gateway-key"]
    assert body["active_model"] == "org/model-a"  # legacy supervisor state is independent


@pytest.mark.parametrize(("code", "payload", "error"), [
    (401, {}, "Gateway inventory returned HTTP 401."),
    (200, {"data": None}, "Gateway returned an invalid inventory."),
])
def test_gateway_inventory_failure_does_not_hide_supervisor_status(upstream, code, payload, error) -> None:
    state, url = upstream
    state.inventory_status = code
    state.inventory = payload
    with TestClient(create_app(make_admin(url, gateway_inventory_url=url))) as client:
        reply = client.get("/api/status").raise_for_status().json()
    assert reply["gateway"] == {"configured": True, "reachable": False, "engines": [], "error": error}
    assert reply["supervisor"]["reachable"] is True


def test_logs_are_truncated_to_requested_lines(upstream) -> None:
    state, url = upstream
    state.logs = [f"line{i}" for i in range(300)]
    with TestClient(create_app(make_admin(url))) as client:
        response = client.get("/api/logs?lines=5")

    assert response.status_code == 200
    assert response.json()["lines"] == [f"line{i}" for i in range(295, 300)]


def test_load_is_forwarded_to_supervisor(upstream) -> None:
    state, url = upstream
    payload = {"model": VOXTRAL_ID, "max_model_len": 4096}
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post("/api/models/load", json=payload)

    assert response.status_code == 202
    assert state.loads == [{**payload, "model_family": "voxtral"}]
    assert ("POST", "/load") in state.calls


def test_load_to_unreachable_tts_engine_names_the_service(upstream) -> None:
    # Mirrors the real failure: the vllm-tts container was never started, so
    # DNS resolution fails. The 502 must name the engine, the URL and the
    # service to start instead of leaking a bare errno.
    _, url = upstream
    settings = make_admin(
        url, supervisor_tts_url="http://vllm-tts.invalid:8001"
    )
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/models/load",
            json={"model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "engine": "tts"},
        )

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "TTS engine supervisor unreachable" in detail
    assert "http://vllm-tts.invalid:8001" in detail
    assert "docker compose up -d vllm-tts" in detail


def test_unload_and_restart_are_forwarded(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        assert client.post("/api/models/unload").status_code == 202
        assert client.post("/api/models/restart").status_code == 202

    assert ("POST", "/unload") in state.calls
    assert ("POST", "/restart") in state.calls


def test_control_errors_are_propagated(upstream) -> None:
    state, url = upstream
    state.control_status = 400
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post("/api/models/load", json={"model": VOXTRAL_ID})

    assert response.status_code == 400


def test_supervisor_unreachable_returns_502() -> None:
    # Bind and immediately close a socket to obtain a port nobody listens on.
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    admin = make_admin(f"http://127.0.0.1:{port}")
    with TestClient(create_app(admin)) as client:
        assert client.get("/api/logs").status_code == 502
        assert client.post("/api/models/unload").status_code == 502


# ---------------------------------------------------------------------------
# POST /api/models/plan (QW5: bridge was unit-tested, route was not)
# ---------------------------------------------------------------------------
def test_plan_previews_stt_load(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post(
            "/api/models/plan",
            json={"model": "mistralai/Voxtral-Mini-4B-Realtime-2602"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["selection"]["stt_id"] == "mistralai/Voxtral-Mini-4B-Realtime-2602"
    assert body["selection"]["tts_id"] is None
    kinds = [a["kind"] for a in body["actions"]]
    assert "supervisor_load" in kinds


def test_plan_routes_tts_engine_to_tts_slot(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post(
            "/api/models/plan",
            json={
                "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                "engine": "tts",
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["selection"]["tts_id"] == "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    assert body["selection"]["stt_id"] is None


def test_plan_missing_model_is_400(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        assert client.post("/api/models/plan", json={}).status_code == 400
        assert client.post("/api/models/plan", json={"model": "  "}).status_code == 400


def test_plan_invalid_model_is_422(upstream) -> None:
    _, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post(
            "/api/models/plan", json={"model": "no/such-model"}
        )
    assert response.status_code == 422
    assert response.json()["detail"] == "invalid selection"


def test_plan_requires_admin_key_when_configured(upstream) -> None:
    _, url = upstream
    admin = make_admin(url, admin_api_key="sekret")
    with TestClient(create_app(admin)) as client:
        assert client.post(
            "/api/models/plan",
            json={"model": "mistralai/Voxtral-Mini-4B-Realtime-2602"},
        ).status_code == 401
        ok = client.post(
            "/api/models/plan",
            json={"model": "mistralai/Voxtral-Mini-4B-Realtime-2602"},
            headers={"X-Admin-Key": "sekret"},
        )
        assert ok.status_code == 200


# ---------------------------------------------------------------------------
# P0 guard: custom-harness ids must never reach a vLLM supervisor
# ---------------------------------------------------------------------------
def test_load_blocks_custom_harness_without_supervisor_call(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post(
            "/api/models/load",
            json={"model": "Systran/faster-whisper-base"},
        )
    assert response.status_code == 400
    assert "custom-harness" in response.json()["detail"]
    assert "factory" in response.json()["detail"]
    assert state.loads == [], "blocked load must not touch the supervisor"
    assert ("POST", "/load") not in state.calls


def test_load_blocks_custom_harness_tts_slot(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post(
            "/api/models/load",
            json={"model": "Ekam/Libra-TTS", "engine": "tts"},
        )
    assert response.status_code == 400
    assert state.loads == []


def test_load_rejects_unknown_engine_param(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post(
            "/api/models/load",
            json={"model": "mistralai/Voxtral-Mini-4B-Realtime-2602", "engine": "bogus"},
        )
    assert response.status_code == 400
    assert "unknown engine" in response.json()["detail"]
    assert state.loads == []


def test_load_rejects_role_mismatch(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        # TTS model into the STT slot.
        response = client.post(
            "/api/models/load",
            json={"model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"},
        )
    assert response.status_code == 422
    assert state.loads == []


def test_load_accepts_underscore_tts_alias(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post(
            "/api/models/load",
            json={
                "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                "engine": "qwen3_tts",
            },
        )
    assert response.status_code == 202
    assert state.loads == [
        {"model": QWEN_TTS_ID, "model_family": "qwen3-tts"}
    ]


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"model": VOXTRAL_ID, "engine": "bogus"}, 400),
        ({"model": VOXTRAL_ID, "engine": 1}, 400),
        ({"model": VOXTRAL_ID, "model_family": "qwen3-tts"}, 400),
        ({"model": VOXTRAL_ID, "model_family": "auto", "family": "qwen3-tts"}, 400),
        ({"model": VOXTRAL_ID, "gpu_memory_utilization": 4}, 400),
        ({"model": "no/such-model"}, 422),
        ({"model": "mistralai/Voxtral-4B-TTS-2603", "engine": "tts"}, 422),
    ],
)
def test_plan_and_load_reject_the_same_invalid_inputs(upstream, payload, status) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        for action in ("plan", "load"):
            response = client.post(f"/api/models/{action}", json=payload)
            assert response.status_code == status, response.text
    assert state.calls == []
    assert state.status["model"] == "org/model-a"


def test_malformed_control_slots_are_400(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        for action in ("unload", "restart"):
            assert client.post(f"/api/models/{action}", json={"engine": 1}).status_code == 400
    assert state.calls == []


def test_catalog_failure_does_not_forward_load(upstream, monkeypatch) -> None:
    import factory.catalog

    def unavailable(_model_id: str) -> None:
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(factory.catalog, "get_model", unavailable)
    state, url = upstream
    with TestClient(create_app(make_admin(url)), raise_server_exceptions=False) as client:
        response = client.post("/api/models/load", json={"model": VOXTRAL_ID})
    assert response.status_code == 500
    assert state.calls == []


def test_custom_preview_is_not_a_supervisor_load(upstream) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        response = client.post("/api/models/plan", json={"model": "Systran/faster-whisper-base"})
    assert response.status_code == 200
    assert [step["kind"] for step in response.json()["actions"]] == ["start_service", "wait_ready"]
    assert state.calls == []


@pytest.mark.parametrize(("model", "slot", "other", "device"), [
    ("Ekam/Libra-TTS", "tts", "stt", "cpu"),
    ("CohereLabs/cohere-transcribe-2.0-vllm", "stt", "tts", "cuda"),
])
def test_custom_preview_commands_pin_the_role_and_exact_device(upstream, model, slot, other, device) -> None:
    state, url = upstream
    with TestClient(create_app(make_admin(url))) as client:
        preview = client.post("/api/models/plan", json={"model": model, "engine": slot}).raise_for_status().json()
    generate, start = preview["compose_commands"]
    args = shlex.split(generate)
    assert args[:5] == ["PYTHONPATH=.", "python", "-m", "factory", "up"]
    assert args[args.index(f"--{slot}") + 1] == model
    assert args[args.index(f"--{other}") + 1] == ""
    assert args[args.index(f"--{slot}-device") + 1] == device
    assert start.endswith("up -d --build api")
    assert state.calls == []

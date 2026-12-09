/* Vanilla dashboard controller for the VoxStack admin service. */
(() => {
  "use strict";

  const KEY_STORAGE = "voxstack-admin-key";
  const REFRESH_MS = 5000;

  const $ = (id) => document.getElementById(id);

  const state = {
    key: sessionStorage.getItem(KEY_STORAGE) || "",
    timer: null,
    catalog: [],
    busy: false,
  };

  /* ------------------------------------------------------------------ */
  /* Helpers                                                             */
  /* ------------------------------------------------------------------ */
  function headers() {
    const result = { "Content-Type": "application/json" };
    if (state.key) result["X-Admin-Key"] = state.key;
    return result;
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      ...options,
      headers: { ...headers(), ...(options.headers || {}) },
    });
    let body = null;
    try {
      body = await response.json();
    } catch (error) {
      body = null;
    }
    if (response.status === 401) {
      showKeyModal(true);
      throw new Error("Admin API key required");
    }
    if (!response.ok) {
      const detail =
        (body && (body.detail || body.error)) || response.statusText;
      throw new Error(`${response.status}: ${detail}`);
    }
    return body;
  }

  function setText(id, value) {
    const node = $(id);
    if (node) node.textContent = value === undefined || value === null ? "—" : value;
  }

  function fmtDuration(seconds) {
    if (!seconds || seconds < 0) return "—";
    const total = Math.floor(seconds);
    const days = Math.floor(total / 86400);
    const hours = Math.floor((total % 86400) / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    if (days) return `${days}d ${hours}h`;
    if (hours) return `${hours}h ${minutes}m`;
    if (minutes) return `${minutes}m ${secs}s`;
    return `${secs}s`;
  }

  function fmtNumber(value) {
    if (value === null || value === undefined) return "—";
    return Number(value).toLocaleString();
  }

  function fmtMs(value) {
    if (value === null || value === undefined) return "—";
    return `${Number(value).toFixed(0)} ms`;
  }

  function pill(node, tone, label) {
    if (!node) return;
    node.className = `pill pill-${tone}`;
    node.textContent = label;
  }

  function setBar(id, fraction, labelId, label) {
    const bar = $(id);
    if (!bar) return;
    const pct = Math.max(0, Math.min(1, Number(fraction) || 0)) * 100;
    bar.style.width = `${pct.toFixed(1)}%`;
    bar.className = pct > 90 ? "bad" : pct > 70 ? "warn" : "";
    if (labelId) setText(labelId, label);
  }

  let toastTimer = null;
  function toast(message, tone = "") {
    const node = $("toast");
    if (!node) return;
    node.textContent = message;
    node.className = `toast ${tone}`;
    requestAnimationFrame(() => node.classList.add("show"));
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      node.classList.remove("show");
    }, 5000);
  }

  /* ------------------------------------------------------------------ */
  /* API key modal                                                       */
  /* ------------------------------------------------------------------ */
  function showKeyModal(focus) {
    $("key-input").value = state.key;
    $("key-modal").classList.remove("hidden");
    if (focus) $("key-input").focus();
  }

  function hideKeyModal() {
    $("key-modal").classList.add("hidden");
  }

  function saveKey() {
    state.key = $("key-input").value.trim();
    if (state.key) sessionStorage.setItem(KEY_STORAGE, state.key);
    else sessionStorage.removeItem(KEY_STORAGE);
    hideKeyModal();
    refreshAll();
  }

  /* ------------------------------------------------------------------ */
  /* Rendering                                                           */
  /* ------------------------------------------------------------------ */
  function phaseTone(phase, reachable) {
    if (!reachable) return "bad";
    switch (phase) {
      case "ready":
        return "good";
      case "starting":
      case "stopping":
        return "warn";
      case "stopped":
        return "muted";
      default:
        return "bad";
    }
  }

  function renderStatus(data) {
    const supervisor = data.supervisor || {};
    const vllm = data.vllm || {};
    const metrics = vllm.metrics || {};

    const reachable = Boolean(supervisor.reachable);
    pill(
      $("conn-pill"),
      reachable ? "good" : "bad",
      reachable ? "connected" : "supervisor offline",
    );

    const phase = supervisor.phase || "unknown";
    pill($("phase-pill"), phaseTone(phase, reachable), phase);

    const active = data.active_model || supervisor.model || null;
    setText($("active-model-name"), active || "No model loaded");

    const meta = [];
    if (supervisor.pid) meta.push(`PID ${supervisor.pid}`);
    if (metrics.sleep_state) meta.push(`sleep: ${metrics.sleep_state}`);
    if (vllm.models && vllm.models.length) {
      meta.push(`vLLM reports ${vllm.models.join(", ")}`);
    }
    if (supervisor.last_error) meta.push(`error: ${supervisor.last_error}`);
    if (!reachable && supervisor.error) meta.push(supervisor.error);
    $("active-model-meta").textContent = meta.length
      ? meta.join(" · ")
      : "Waiting for the supervisor…";

    setText($("stat-uptime"), fmtDuration(supervisor.uptime_seconds));
    setText($("stat-pid"), supervisor.pid || "—");
    setText($("stat-running"), fmtNumber(metrics.requests_running));
    setText($("stat-waiting"), fmtNumber(metrics.requests_waiting));

    if (data.tts_configured) {
      const tts = data.supervisor_tts || {};
      const ttsModel = data.active_model_tts || tts.model || "no model";
      setText($("stat-tts"), `${tts.phase || "?"} · ${ttsModel}`);
    } else {
      setText($("stat-tts"), "not configured");
    }
    setText($("stat-ttft"), fmtMs(metrics.time_to_first_token_ms_avg));
    setText($("stat-e2e"), fmtMs(metrics.e2e_latency_ms_avg));
    setText($("stat-prompt-tokens"), fmtNumber(metrics.prompt_tokens_total));
    setText($("stat-gen-tokens"), fmtNumber(metrics.generation_tokens_total));
    setText($("stat-ws"), fmtNumber(metrics.websocket_connections_active));

    const cache = metrics.cache || null;
    setText($("stat-blocks"), cache && cache.num_gpu_blocks ? fmtNumber(cache.num_gpu_blocks) : "—");

    const gpu = supervisor.gpu || null;
    if (gpu) {
      setText($("gpu-name"), gpu.name);
      const used = gpu.memory_used_mib;
      const total = gpu.memory_total_mib;
      const fraction = total ? used / total : 0;
      setBar(
        "gpu-mem-bar",
        fraction,
        "gpu-mem-label",
        total ? `${fmtNumber(used)} / ${fmtNumber(total)} MiB` : "—",
      );
      setText($("gpu-util"), `${gpu.utilization_percent ?? "—"}%`);
      setText($("gpu-temp"), `${gpu.temperature_c ?? "—"} °C`);
    } else {
      setText($("gpu-name"), "nvidia-smi unavailable");
      setBar("gpu-mem-bar", 0, "gpu-mem-label", "—");
      setText($("gpu-util"), "—");
      setText($("gpu-temp"), "—");
    }

    const kv = metrics.kv_cache_usage_perc;
    if (kv === null || kv === undefined) {
      setBar("kv-bar", 0, "kv-label", "—");
    } else {
      setBar("kv-bar", kv, "kv-label", `${(kv * 100).toFixed(1)}%`);
    }

    // Grey out controls while the engine is transitioning.
    const transitioning = ["starting", "stopping"].includes(phase);
    $("restart-btn").disabled = state.busy || !reachable || transitioning;
    $("unload-btn").disabled = state.busy || !reachable || phase === "stopped";

    renderCatalog(data);
  }

  function renderCatalog(data) {
    const body = $("catalog-body");
    if (!body) return;
    if (!state.catalog.length) {
      body.innerHTML =
        '<tr><td colspan="5" class="muted">Catalog unavailable</td></tr>';
      return;
    }

    const active = data.active_model || (data.supervisor && data.supervisor.model);
    const activeTts =
      data.active_model_tts ||
      (data.supervisor_tts && data.supervisor_tts.model);
    // A name match alone is not enough: only mark Loaded when that engine
    // actually serves (a crashed engine keeps reporting its last model id).
    const sttPhase = data.supervisor && data.supervisor.phase;
    const ttsPhase = data.supervisor_tts && data.supervisor_tts.phase;
    const serving = (phase) => phase === "ready" || phase === "starting";

    body.innerHTML = "";
    for (const model of state.catalog) {
      const row = document.createElement("tr");
      const isActive =
        (active === model.id && serving(sttPhase)) ||
        (activeTts === model.id && serving(ttsPhase));

      const nameCell = document.createElement("td");
      const nameWrap = document.createElement("div");
      nameWrap.className = "model-cell";
      const name = document.createElement("strong");
      name.textContent = model.label || model.id;
      const id = document.createElement("span");
      id.className = "muted small";
      id.textContent = model.id;
      nameWrap.append(name, id);
      if (model.notes) {
        const note = document.createElement("span");
        note.className = "muted small";
        note.textContent = model.notes;
        nameWrap.append(note);
      }
      nameCell.append(nameWrap);

      const taskCell = document.createElement("td");
      const taskTag = document.createElement("span");
      taskTag.className = "tag";
      taskTag.textContent = model.task || "—";
      taskCell.append(taskTag);

      const sizeCell = document.createElement("td");
      sizeCell.textContent = model.parameters || "—";

      const compatCell = document.createElement("td");
      const compat = document.createElement("span");
      const kind = model.tts ? "tts" : model.streaming ? "realtime" : "offline";
      compat.className = `tag ${model.gateway_compatible ? "tag-good" : "tag-warn"}`;
      compat.textContent = kind;
      compat.title = model.gateway_compatible
        ? model.tts
          ? "Works with POST /v1/audio/speech"
          : "Works with /v1/realtime and /v1/stream"
        : "Not compatible with this gateway's realtime or TTS paths";
      compatCell.append(compat);

      const actionCell = document.createElement("td");
      const load = document.createElement("button");
      load.type = "button";
      load.className = isActive ? "btn btn-ghost" : "btn btn-primary";
      load.textContent = isActive ? "Loaded" : "Load";
      load.disabled = isActive || state.busy;
      const target = model.tts ? { engine: "tts" } : {};
      load.addEventListener("click", () => loadModel(model.id, target));
      actionCell.append(load);

      if (isActive) {
        const badge = document.createElement("span");
        badge.className = "tag tag-current";
        badge.textContent = "current";
        badge.style.marginLeft = "0.4rem";
        actionCell.append(badge);
      }

      row.append(nameCell, taskCell, sizeCell, compatCell, actionCell);
      body.append(row);
    }
  }

  function renderLogs(payload) {
    const node = $("logs");
    if (!node) return;
    const lines = (payload && payload.lines) || [];
    node.textContent = lines.length ? lines.join("\n") : "(no log output yet)";
    node.scrollTop = node.scrollHeight;
  }

  /* ------------------------------------------------------------------ */
  /* Loaders                                                             */
  /* ------------------------------------------------------------------ */
  async function refreshStatus() {
    const data = await api("/api/status");
    renderStatus(data);
    renderEngineAvailability(data);
    return data;
  }

  function renderEngineAvailability(status) {
    // Grey out the TTS engine while its supervisor is unreachable so a load
    // cannot fail with a DNS error; the hint tells the operator to start
    // the vllm-tts service.
    const tts = (status && status.supervisor_tts) || {};
    const configured = status && status.tts_configured !== false;
    const reachable = !configured || !!tts.reachable;
    for (const id of ["load-engine", "log-engine"]) {
      const select = $(id);
      if (!select) continue;
      const option = select.querySelector('option[value="tts"]');
      if (option) {
        option.disabled = !reachable;
        option.textContent = reachable
          ? "TTS engine (:8002)"
          : "TTS engine (:8002) — not running";
      }
      if (!reachable && select.value === "tts") select.value = "stt";
    }
    const hint = $("engine-hint");
    if (!hint) return;
    if (reachable) {
      hint.classList.add("hidden");
      return;
    }
    hint.classList.remove("hidden");
    hint.textContent =
      "TTS engine supervisor unreachable" +
      (tts.error ? ` (${tts.error})` : "") +
      " — start the vllm-tts service to load TTS models.";
  }

  const PIPELINE_LINKS = [
    { key: "agent_pipeline", label: "Voice agent pipeline", primary: true },
    { key: "stt_demo", label: "STT demo" },
    { key: "tts_demo", label: "TTS demo" },
    { key: "gateway_docs", label: "Gateway API docs" },
    { key: "agent_health", label: "Agent health" },
    { key: "gateway_health", label: "Gateway health" },
  ];

  async function refreshLinks() {
    let info = null;
    try {
      info = await api("/api/info");
    } catch (error) {
      console.warn("info refresh failed", error);
    }
    const links = (info && info.links) || {};
    const blurb = $("pipeline-blurb");
    if (blurb) {
      blurb.textContent =
        "Voice agent pipeline: microphone → gateway STT → LLM → gateway TTS → speaker. " +
        "The demos exercise each stage on its own.";
    }
    const row = $("pipeline-links");
    if (!row) return;
    row.replaceChildren();
    let shown = 0;
    for (const { key, label, primary } of PIPELINE_LINKS) {
      if (!links[key]) continue;
      const anchor = document.createElement("a");
      anchor.className = primary ? "btn btn-primary" : "btn";
      anchor.href = links[key];
      anchor.target = "_blank";
      anchor.rel = "noopener";
      anchor.textContent = label;
      row.appendChild(anchor);
      shown += 1;
    }
    if (!shown) {
      const empty = document.createElement("span");
      empty.className = "muted small";
      empty.textContent = "No entry points configured.";
      row.appendChild(empty);
    }
    void checkDemosServer(links);
  }

  async function checkDemosServer(links) {
    // The demo pages are static files served by ./scripts/serve-demos.sh, not
    // by any container. If that server is down the links above go nowhere, so
    // say so and name the script. Probed from the browser: the admin API has
    // no view of the operator's localhost.
    const hint = $("demos-hint");
    if (!hint) return;
    hint.classList.add("hidden");
    const base = demoBaseUrl(links);
    if (!base) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 4000);
    try {
      await fetch(base + "/", { mode: "no-cors", signal: ctrl.signal });
    } catch (error) {
      hint.textContent =
        "Standalone demo server not running at " +
        base +
        " — start it with ./scripts/serve-demos.sh (the pipeline and docs links above work without it).";
      hint.classList.remove("hidden");
    } finally {
      clearTimeout(timer);
    }
  }

  function demoBaseUrl(links) {
    for (const key of ["agent_pipeline", "stt_demo", "tts_demo"]) {
      if (links[key]) {
        try {
          return new URL(links[key]).origin;
        } catch (error) {
          return null;
        }
      }
    }
    return null;
  }

  async function refreshCatalog() {
    try {
      const data = await api("/api/catalog");
      state.catalog = (data && data.models) || [];
    } catch (error) {
      /* Keep the previous catalog so a transient failure is not destructive. */
      console.warn("catalog refresh failed", error);
    }
  }

  function logsPinnedToBottom() {
    const node = $("logs");
    if (!node) return true;
    return node.scrollHeight - node.scrollTop - node.clientHeight < 40;
  }

  function setLogsState(paused) {
    const node = $("logs-state");
    if (!node) return;
    node.textContent = paused ? "paused — scroll down to resume" : "live";
  }

  async function refreshLogs(force) {
    // Never yank the pane while the operator is reading history: the
    // auto-refresh only replaces the log when it is pinned to the bottom.
    if (!force && !logsPinnedToBottom()) {
      setLogsState(true);
      return;
    }
    const lines = Number($("log-lines").value) || 200;
    const engine = $("log-engine") ? $("log-engine").value : "stt";
    const query = `lines=${encodeURIComponent(lines)}&engine=${encodeURIComponent(engine)}`;
    try {
      const data = await api(`/api/logs?${query}`);
      renderLogs(data);
      setLogsState(false);
    } catch (error) {
      $("logs").textContent = `Could not load logs: ${error.message}`;
    }
  }

  async function refreshAll(force) {
    if (state.busy) return;
    try {
      await refreshStatus();
    } catch (error) {
      pill($("conn-pill"), "bad", "admin unreachable");
      console.warn("status refresh failed", error);
      return;
    }
    await Promise.allSettled([
      refreshLinks(),
      refreshCatalog(),
      refreshLogs(force),
    ]);
  }

  /* ------------------------------------------------------------------ */
  /* Actions                                                             */
  /* ------------------------------------------------------------------ */
  function setBusy(value) {
    state.busy = value;
    $("restart-btn").disabled = value;
    $("unload-btn").disabled = value;
  }

  function showMessage(message, tone) {
    const node = $("load-message");
    node.textContent = message;
    node.className = `message ${tone || ""}`;
    node.classList.remove("hidden");
  }

  async function loadModel(modelId, body = {}) {
    if (!modelId) {
      showMessage("Enter a model id first.", "bad");
      return;
    }
    setBusy(true);
    showMessage(`Loading ${modelId}… this can take several minutes.`, "");
    try {
      const result = await api("/api/models/load", {
        method: "POST",
        body: JSON.stringify({ model: modelId, ...body }),
      });
      showMessage(`Load requested for ${modelId}.`, "good");
      toast(`Loading ${modelId}`, "good");
      if (result) renderStatus(result);
      setTimeout(() => refreshAll(true), 1500);
    } catch (error) {
      showMessage(`Load failed: ${error.message}`, "bad");
      toast(`Load failed: ${error.message}`, "bad");
    } finally {
      setBusy(false);
    }
  }

  async function unloadModel() {
    if (!confirm("Stop vLLM and free the GPU?")) return;
    setBusy(true);
    try {
      await api("/api/models/unload", { method: "POST", body: "{}" });
      toast("vLLM unloaded", "good");
      await refreshAll(true);
    } catch (error) {
      toast(`Unload failed: ${error.message}`, "bad");
    } finally {
      setBusy(false);
    }
  }

  async function restartModel() {
    if (!confirm("Restart vLLM with the current model and arguments?")) return;
    setBusy(true);
    try {
      await api("/api/models/restart", { method: "POST", body: "{}" });
      toast("Restart requested", "good");
      setTimeout(() => refreshAll(true), 1500);
    } catch (error) {
      toast(`Restart failed: ${error.message}`, "bad");
    } finally {
      setBusy(false);
    }
  }

  function submitLoadForm(event) {
    event.preventDefault();
    const model = $("load-model").value.trim();
    const body = {};
    const maxLen = $("load-max-len").value.trim();
    const kv = $("load-kv").value.trim();
    const gpuUtil = $("load-gpu-util").value.trim();
    const extra = $("load-extra").value.trim();
    const family = $("load-family").value;

    if (maxLen) body.max_model_len = Number(maxLen);
    if (kv) body.kv_cache_memory_bytes = Number(kv);
    if (gpuUtil) body.gpu_memory_utilization = Number(gpuUtil);
    if (extra) body.extra_args = extra.split(/\s+/);
    if (family && family !== "auto") body.model_family = family;
    if ($("load-engine").value === "tts") body.engine = "tts";

    loadModel(model, body);
  }

  /* ------------------------------------------------------------------ */
  /* Wiring                                                              */
  /* ------------------------------------------------------------------ */
  function startAutoRefresh() {
    stopAutoRefresh();
    if ($("auto-refresh").checked) {
      state.timer = setInterval(refreshAll, REFRESH_MS);
    }
  }

  function stopAutoRefresh() {
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
  }

  function init() {
    $("refresh-btn").addEventListener("click", () => refreshAll(true));
    $("restart-btn").addEventListener("click", restartModel);
    $("unload-btn").addEventListener("click", unloadModel);
    $("load-form").addEventListener("submit", submitLoadForm);
    $("key-btn").addEventListener("click", () => showKeyModal(true));
    $("key-save").addEventListener("click", saveKey);
    $("key-clear").addEventListener("click", () => {
      $("key-input").value = "";
      saveKey();
    });
    $("key-close").addEventListener("click", hideKeyModal);
    $("key-input").addEventListener("keydown", (event) => {
      if (event.key === "Enter") saveKey();
    });
    $("auto-refresh").addEventListener("change", startAutoRefresh);
    $("log-lines").addEventListener("change", () => refreshLogs(true));
    $("log-engine").addEventListener("change", () => refreshLogs(true));

    refreshAll();
    startAutoRefresh();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
